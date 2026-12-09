# Architecture & Design: `hvdc_dga_fusion`

## 1. Subsystem Decomposition

The codebase is organized as seven decoupled domain subpackages under `src/hvdc_dga_fusion/` plus a top-level coordinator, HTTP API, and CLI runner. Cross-subpackage imports are strictly acyclic and pass exclusively through public `__init__.py`, `contracts.py`, or `service.py` interfaces.

1. `substation_gas_feed`: Parses raw substation DGA telemetry payloads, slices micro-batches, applies causal timestamp cutoffs, enforces canonical `(station_id, sample_ts_ms, seq_id)` ordering, and annotates offline calibration slots and dead-channel masks.
2. `dead_sensor_zero`: Binds active `CalibrationSnapshot` baselines and scales, isolates missing sentinels and masked slots so they contribute strictly zero weight, computes centered statistics without large-offset cancellation loss, and guards zero-variance or extreme-magnitude inputs.
3. `dga_ratio_reducer`: Derives stabilized HVDC gas ratios (`CH4/H2`, `C2H2/C2H4`, `C2H4/C2H6`, `CO/H2`) and high-precision multi-station partial reductions that combine associatively across stations and batch boundaries.
4. `oil_fault_accum`: Maps reduced DGA feature summaries to 4-class fault logits (`normal`, `partial_discharge`, `thermal_overheat`, `arc_discharge`), performs stable probability normalization, applies L2 norm clipping and exponential decay, and isolates version-tagged accumulators.
5. `gas_outlier_arbiter`: Evaluates converter switching-transient gas spikes against sustained incipient fault profiles, attenuates isolated transient glitches without dropping true multi-gas fault signatures, and enforces the active calibration version fence.
6. `grid_ckpt_ledger`: Persists calibration versions, committed shard receipts, fault weight snapshots, and shard retraction records in SQLite WAL with `BEGIN IMMEDIATE` optimistic locking, idempotency keys, and version rollback propagation.
7. `chroma_replay_bench`: Executes 5-mode numerical parity checks (single, micro-batch, full-batch, shuffled, calibration-padded) and measures linear throughput, P95 latency, and `tracemalloc` peak memory footprint.

## 2. Cross-Subsystem State & Version Propagation

```
grid_ckpt_ledger (active calib_version, lock_rev)
   ├──> dead_sensor_zero (version-bound baselines & scales)
   │       └──> dga_ratio_reducer (canonical multi-station sufficient stats)
   │               └──> oil_fault_accum (version-tagged clipped weight delta)
   │                       └──> gas_outlier_arbiter (transient gate & version fence)
   └──<─────────────────────────── coordinator commit / rollback / retract
```

When `grid_ckpt_ledger` executes a calibration rollback (for example, reverting `calib-v3` back to `calib-v2`) or retracts a late faulty station shard:
1. The ledger updates the active version pointer and marks superseded version commits or retracted shard records inactive inside a single `BEGIN IMMEDIATE` transaction.
2. `gas_outlier_arbiter` updates its version fence so any in-flight batch carrying a superseded `calib_version` or retracted `shard_id` is rejected before weight commit.
3. `oil_fault_accum` restores its accumulator matrix from the target snapshot checkpoint and discards all unmerged deltas bound to invalidated versions, preventing stale state leakage.

## 3. Linear Complexity Guarantees

- Telemetry slicing, masking, and canonical sorting run in `O(N log N)` for multi-station ordering and `O(N)` for reduction and accumulation, avoiding quadratic re-scans of historical buffers.
- High-precision sufficient statistics use fixed-size per-channel state (`O(C)` memory where `C=6` gas channels), keeping memory bounded across large stream counts.
