"""Integration tests for coordinator, CLI commands, and HTTP API routes."""

import io
import json
from contextlib import redirect_stdout
import threading
import unittest
import urllib.request

from hvdc_dga_fusion.cli import run_cli
from hvdc_dga_fusion.coordinator import HvdcDgaCoordinator
from hvdc_dga_fusion.http_api import DgaRouter, make_http_server


def _sample_records(version: str = "calib-v1") -> list[dict[str, object]]:
    return [
        {
            "station_id": "CS-NORTH", "transformer_id": "T01", "sample_ts_ms": 1700000001000,
            "seq_id": 1, "shard_id": "sh-n-1", "calib_version": version,
            "concentrations_ppm": {"h2": 45.0, "ch4": 19.0, "c2h2": 1.8, "co": 240.0, "c2h4": 22.0, "c2h6": 13.0},
        },
        {
            "station_id": "CS-SOUTH", "transformer_id": "T02", "sample_ts_ms": 1700000002000,
            "seq_id": 2, "shard_id": "sh-s-1", "calib_version": version,
            "concentrations_ppm": {"h2": 32.0, "ch4": 15.0, "c2h2": 0.5, "co": 225.0, "c2h4": 17.0, "c2h6": 11.0},
        },
    ]


class TestCliAndHttp(unittest.TestCase):
    def test_router_health_routes_and_unknown_404(self) -> None:
        coord = HvdcDgaCoordinator(":memory:")
        try:
            router = DgaRouter(coord)
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code_r, routes_body = router.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            self.assertGreaterEqual(len(routes_body["routes"]), 5)

            code_404, missing = router.dispatch("GET", "/nonexistent")
            self.assertEqual(code_404, 404)
            self.assertIn("error", missing)
        finally:
            coord.close()

    def test_router_fuse_publish_rollback_and_retract_flow(self) -> None:
        coord = HvdcDgaCoordinator(":memory:")
        try:
            router = DgaRouter(coord)
            c1, fuse1 = router.dispatch(
                "POST",
                "/api/v1/dga/fuse",
                {"records": _sample_records("calib-v1"), "commit_id": "http-c1"},
            )
            self.assertEqual(c1, 200)
            self.assertEqual(fuse1["commit"]["calib_version"], "calib-v1")

            c2, pub = router.dispatch(
                "POST",
                "/api/v1/snapshots/publish",
                {"calib_version": "calib-v2", "expected_lock_rev": fuse1["commit"]["lock_rev"]},
            )
            self.assertEqual(c2, 200)
            self.assertEqual(pub["calib_version"], "calib-v2")

            # Stale v1 record must be blocked by version fence
            c_stale, _ = router.dispatch(
                "POST",
                "/api/v1/dga/fuse",
                {"records": _sample_records("calib-v1"), "commit_id": "http-stale"},
            )
            self.assertEqual(c_stale, 422)

            c_rb, rb_body = router.dispatch(
                "POST",
                "/api/v1/snapshots/rollback",
                {"target_version": "calib-v1"},
            )
            self.assertEqual(c_rb, 200)
            self.assertEqual(rb_body["rollback"]["restored_version"], "calib-v1")

            c_ret, ret_body = router.dispatch(
                "POST",
                "/api/v1/shards/retract",
                {"shard_id": "sh-n-1"},
            )
            self.assertEqual(c_ret, 200)
            self.assertIn("sh-n-1", ret_body["retracted_shards"])
        finally:
            coord.close()

    def test_router_optimistic_lock_conflict_returns_409(self) -> None:
        coord = HvdcDgaCoordinator(":memory:")
        try:
            router = DgaRouter(coord)
            code, body = router.dispatch(
                "POST",
                "/api/v1/dga/fuse",
                {
                    "records": _sample_records("calib-v1"),
                    "commit_id": "bad-lock",
                    "expected_lock_rev": 999,
                },
            )
            self.assertEqual(code, 409)
            self.assertEqual(body["actual_lock_rev"], 1)
        finally:
            coord.close()

    def test_router_snapshots_and_parity_endpoints(self) -> None:
        coord = HvdcDgaCoordinator(":memory:")
        try:
            router = DgaRouter(coord)
            c_snap, snap_body = router.dispatch("GET", "/api/v1/snapshots")
            self.assertEqual(c_snap, 200)
            self.assertEqual(snap_body["active_snapshot"]["calib_version"], "calib-v1")

            c_par, par_body = router.dispatch("GET", "/api/v1/replay/parity")
            self.assertEqual(c_par, 200)
            self.assertTrue(par_body["all_modes_equivalent"])
        finally:
            coord.close()

    def test_ephemeral_http_server_smoke(self) -> None:
        server, coord = make_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            coord.close()

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = run_cli(["demo"])
        self.assertEqual(rc_demo, 0)
        self.assertTrue(json.loads(buf_demo.getvalue())["parity_equivalent"])

        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_bench = run_cli(["bench", "--items", "120"])
        self.assertEqual(rc_bench, 0)
        self.assertTrue(json.loads(buf_bench.getvalue())["linear_budget_ok"])

        buf_replay = io.StringIO()
        with redirect_stdout(buf_replay):
            rc_replay = run_cli(["fault-replay"])
        self.assertEqual(rc_replay, 0)
        self.assertTrue(json.loads(buf_replay.getvalue())["passed"])


if __name__ == "__main__":
    unittest.main()
