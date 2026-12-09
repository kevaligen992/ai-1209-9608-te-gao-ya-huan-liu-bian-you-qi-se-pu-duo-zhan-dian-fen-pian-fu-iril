# Technical Specification: `hvdc_dga_fusion`

## 1. Domain Data Contracts

### 1.1 Telemetry Frame (`GasTelemetrySample`)
- `station_id`: substation identifier (e.g., `"CS-01"`, `"CS-02"`).
- `transformer_id`: converter transformer unit identifier.
- `sample_ts_ms`: UTC millisecond timestamp of oil-gas sampling.
- `seq_id`: monotonic sequence number within station chromatograph.
- `shard_id`: transport shard identifier for idempotency and retraction.
- `concentrations_ppm`: mapping across `h2`, `ch4`, `c2h2`, `co`, `c2h4`, `c2h6` (floats or `None`).
- `is_calibration_slot`: boolean marking offline carrier-gas / standard-gas check frames.
- `slot_mask`: `1` for active online telemetry, `0` for padded/empty carrier frames.

### 1.2 Calibration Version Snapshot (`CalibrationSnapshot`)
- `calib_version`: version identifier string (e.g., `"calib-v1"`, `"calib-v2"`).
- `baselines_ppm`: per-gas baseline offsets in ppm.
- `scales_ppm`: per-gas scaling denominators in ppm.
- `decay_factor`: exponential decay factor applied per commit step (`(0, 1]`).
- `clip_norm`: L2 norm threshold for accumulated classifier weight updates.
- `lock_rev`: monotonic integer revision for optimistic concurrency control.

## 2. Numerical & Causal Invariants

1. **Zero-Contribution Masking**: Any sample with `is_calibration_slot=True`, `slot_mask == 0`, or channels equal to configured sentinel values (`-9999.0`, `-999.0`, `None`, `NaN`, `Inf`) must contribute `0` weight to active channel counts, centered moment sums, gas ratio accumulators, and classifier weight updates.
2. **Causal Cutoff**: When `cutoff_ts_ms` is specified, frames with `sample_ts_ms > cutoff_ts_ms` are excluded prior to normalization and reduction.
3. **Batch & Order Invariance**: Given a fixed active set of valid frames and active `calib_version`, the reduced feature vector and classifier weight update must match across:
   - Single-item streaming (`batch_size=1`)
   - Arbitrary micro-batch slicing (`batch_size=k`)
   - Full-batch execution (`batch_size=N`)
   - Arbitrary input permutation / multi-station shard interleaving
   - Arbitrary insertion of masked calibration/padding slots
4. **Scale & Offset Stability**: Constant background offsets up to `1e9` ppm, degenerate zero-variance channels, and extreme concentrations (`1e-160` to `1e150` ppm) must never yield `NaN`, `Inf`, or `ZeroDivisionError`.
5. **Version & Retraction Isolation**: Rolling back `calib_version` or retracting a committed `shard_id` invalidates accumulated deltas created under the superseded version or retracted shard and fences stale updates from further commit.

## 3. Persistence & Concurrency Semantics

- SQLite database uses `PRAGMA journal_mode=WAL` and `PRAGMA synchronous=NORMAL`.
- All state-mutating commits execute under `BEGIN IMMEDIATE` and verify `expected_lock_rev == current_lock_rev`; mismatches raise `OptimisticLockConflict`.
- Repeated submissions with an identical `commit_id` return the previously recorded commit receipt without re-applying classifier weight deltas.
- **Scoped retraction**: `retract_shard(shard_id)` invalidates only `snapshot_commits` whose `shard_ids_json` actually contains the shard. Commits for later independent normal shards remain `committed`; the retraction transaction also marks the shard's `telemetry_records` rows `retracted` and suspends every `judgment_verdicts` row whose scope touches the shard.
- **Durable correction inbox**: every fused frame and every correction payload is upserted into `telemetry_records` keyed by the deterministic frame identity `(station_id, transformer_id, sample_ts_ms, seq_id, shard_id)`; correction batches are tracked in `correction_batches`. A correction receipt is returned only after the rows commit, so received-but-uncomputed 补报 survive coordinator/process restart.
- **Authoritative reconciliation**: `reconcile_corrections` reduces all active canonical records (normal + corrections, excluding retracted shards) through the same deterministic full-batch pipeline as the parity verifier and commits the rebuilt ratios/weights as an idempotent `reconciliation_runs`/`snapshot_commits` row under the optimistic lock; downstream normalizer, accumulator, and arbiter fence are re-synced before the call returns, so ledger and discriminator change atomically from the caller's perspective.
- **Result validity**: each fusion result receives a system-derived `validity` decision. Scopes intersecting a retracted/suspended shard are `usable=false, judgment_enabled=false`; clean scopes remain fully usable (including their fault judgment) while the correction inbox is still collecting.
- **Budget**: ingesting `N` corrections is `O(N)` with one bulk transaction per batch and reconciliation is a single `O(N)` reduction; for `N=400` both wall time and `tracemalloc` peak memory of the correction path must stay within `3x` of one full-batch verification.
