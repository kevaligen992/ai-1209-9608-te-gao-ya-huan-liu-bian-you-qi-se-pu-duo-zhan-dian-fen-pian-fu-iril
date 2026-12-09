> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# HVDC Converter Transformer DGA Multi-Station Shard Fusion

`hvdc_dga_fusion` is a pure Python 3.11 standard-library engine for multi-station dissolved gas analysis (DGA: `H2`, `CH4`, `C2H2`, `CO`, `C2H4`, `C2H6`) across ultra-high-voltage direct current (HVDC) converter transformers. It aggregates online oil-chromatograph telemetry shards across substations, masks offline calibration slots and faulty sensor sentinels, reduces cross-station gas ratios deterministically, accumulates fault-classifier weights, and synchronizes calibration snapshots via an optimistic-locked SQLite WAL ledger.

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m hvdc_dga_fusion.cli demo
PYTHONPATH=src python3 -m hvdc_dga_fusion.cli bench --items 400
PYTHONPATH=src python3 -m hvdc_dga_fusion.cli fault-replay
PYTHONPATH=src python3 -m hvdc_dga_fusion.cli correction-replay
PYTHONPATH=src python3 -m hvdc_dga_fusion.cli correction-bench --items 400

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m hvdc_dga_fusion.cli serve --host 0.0.0.0 --port 8000
```

## Capabilities

- **Zero external dependencies**: built strictly on the Python 3.11 standard library (`sqlite3`, `decimal`, `math`, `http.server`, `argparse`, `unittest`, `tracemalloc`).
- **Deterministic batch & shard parity**: single-sample streaming, micro-batching, full-batch aggregation, arbitrary record shuffles, and padded calibration batches converge to identical reduced feature summaries and updated fault weights.
- **Strict slot & causal isolation**: offline chromatograph calibration slots, sentinel-masked dead channels, and future-timestamped frames contribute zero weight to moments, gas ratios, and classifier steps.
- **Numerical stability**: handles large constant CO/H2 background offsets without cancellation drift, zero-variance channel runs without division errors, and extreme concentration or logit magnitudes without overflow/underflow.
- **Transactional calibration ledger**: SQLite WAL storage with `BEGIN IMMEDIATE` optimistic lock verification (`expected_lock_rev`), idempotent commit deduplication, late-shard retraction, and version rollback isolation across downstream accumulators.
- **False-alarm correction & reconciliation**: retracting a false alarm invalidates *only* commits that actually carry the retracted shard (later normal shards stay in the ledger), suspends the affected verdicts, and immediately rebuilds authoritative gas ratios and classifier weights from a durable canonical frame store. Out-of-order supplementary (`补报`) records land in a SQLite correction inbox first (surviving process interruption), and a single O(N) reconciliation converges ratios and weights to the bit-exact error-free full-batch result. A system-derived `validity` block marks every result usable or suspended by scope, so unaffected stations keep producing data and judgments while false-alarm-affected discriminators are disabled.

## HTTP Endpoints

- `GET /healthz`: service readiness and active calibration version.
- `GET /routes`: available HTTP routes.
- `POST /api/v1/dga/fuse`: ingest station DGA shards, perform reduction, weight accumulation, and ledger commit.
- `GET /api/v1/snapshots`: inspect active calibration rules, lock revision, and committed shard summaries.
- `POST /api/v1/snapshots/rollback`: roll back active calibration version and quarantine invalidated accumulator state.
- `POST /api/v1/shards/retract`: retract a late/faulty station shard, narrow-invalidate its commits, suspend affected verdicts, and synchronously rebuild corrected state.
- `POST /api/v1/corrections` (alias `/api/v1/correction`, `/api/v1/shards/correct`): durably ingest out-of-order supplementary/backfill reports into the correction inbox (`{"records": [...], "correction_id": "..."}`); `{"reconcile": true}` rebuilds immediately.
- `POST /api/v1/dga/correct`: one-shot correction = durable ingest + authoritative full-batch reconciliation.
- `POST /api/v1/corrections/reconcile`: rebuild gas ratios and fault weights over the whole canonical store (retracted shards excluded).
- `POST /api/v1/corrections/recover`: resume and apply inbox records still awaiting computation after an interruption.
- `GET /api/v1/corrections`: inbox batches, pending counts, latest reconciliation, retracted shards, and suspended judgments.
- `GET /api/v1/judgments`: every registered verdict with its `judgment_enabled`/`verdict_status` and the authoritative corrected judgment.
- `GET /api/v1/replay/parity`: execute on-demand single/micro/full/shuffled/padded parity verification.

Each `/api/v1/dga/fuse` response carries a `validity` block (`usable`, `judgment_enabled`, `status`, `affected_shards`, …) computed from ledger retraction/suspension state and the open correction inbox.

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18367` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18367/healthz
docker compose down --remove-orphans -v
```
