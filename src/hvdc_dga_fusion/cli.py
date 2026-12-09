"""Command-line entrypoints for demo, linear bench, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
from typing import Sequence

from hvdc_dga_fusion.chroma_replay_bench.service import ChromaReplayVerifier
from hvdc_dga_fusion.coordinator import HvdcDgaCoordinator
from hvdc_dga_fusion.correction_reconcile.service import (
    run_correction_budget_probe,
    run_correction_scenario,
)
from hvdc_dga_fusion.http_api import make_http_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hvdc-dga-fusion",
        description="HVDC converter transformer multi-station DGA shard fusion CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end fusion, rollback, and parity demo")
    demo_p.add_argument("--db", default=":memory:", help="SQLite ledger path")

    bench_p = sub.add_parser("bench", help="Run O(N) scalability and memory benchmark")
    bench_p.add_argument("--items", type=int, default=2000, help="Number of station frames")
    bench_p.add_argument("--batch-size", type=int, default=16, help="Micro-batch size")

    sub.add_parser("fault-replay", help="Replay numerical, causal, and ledger rollback faults")

    corr_replay_p = sub.add_parser(
        "correction-replay",
        help="Replay false-alarm retraction, out-of-order backfill, restart recovery, and parity",
    )

    corr_bench_p = sub.add_parser(
        "correction-bench",
        help="Measure 400-record correction time/peak-memory budget vs full-batch verification",
    )
    corr_bench_p.add_argument("--items", type=int, default=400, help="Number of correction records")
    corr_bench_p.add_argument("--seed", type=int, default=2026, help="Synthetic stream seed")

    serve_p = sub.add_parser("serve", help="Start HTTP diagnostic API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--db",
        default=os.environ.get("HVDC_DGA_DB", ":memory:"),
        help="SQLite ledger path",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        coord = HvdcDgaCoordinator(db_path=args.db)
        try:
            result = coord.run_demo_cycle()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("parity_equivalent") else 1
        finally:
            coord.close()

    if args.command == "bench":
        verifier = ChromaReplayVerifier()
        report = verifier.run_linear_benchmark(
            items=max(64, int(args.items)),
            micro_batch_size=max(1, int(args.batch_size)),
        )
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.linear_budget_ok else 1

    if args.command == "fault-replay":
        verifier = ChromaReplayVerifier()
        report = verifier.run_adversarial_fault_replay()
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.passed else 1

    if args.command == "correction-replay":
        report = run_correction_scenario()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report.get("passed") else 1

    if args.command == "correction-bench":
        report = run_correction_budget_probe(items=max(64, int(args.items)), seed=int(args.seed))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report.get("budget_ok") else 1

    if args.command == "serve":
        server, coord = make_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    return 2


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
