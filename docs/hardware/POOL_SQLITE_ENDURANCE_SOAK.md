# MatrixFlow Hardware Pool SQLite Endurance Soak

**Branch:** `matrixflow-pool-sqlite-soak-v1`

## Objective

Qualify a different part of MatrixFlow from the previous embodied-relay test:
the hardware-pool control-plane's SQLite task queue under sustained concurrent
load. This is a two-hour run on independent Ubuntu x86-64 and ARM64 hosted
runners, with eight simulated pool identities per runner and four concurrent
active FP4 workers.

## What is exercised

- Continuous insertion of bounded FP4 vector-add tasks into SQLite WAL mode.
- Four concurrent worker loops claiming leases and completing tasks.
- Independent SHA-256 verification of every packed FP4 result.
- Reopening the same SQLite database through fresh HardwarePool instances
  every 20 batches, while work continues.
- Audit-event growth and final SQLite `PRAGMA integrity_check`.
- Queue drain and exact accounting of submitted versus completed tasks.

The test uses the existing `HardwarePool` manager and `WorkerRuntime`.
It does not create another queue implementation or networking stack.

## Qualification criteria

Both architecture jobs must run for 7,200 seconds, finish with the
`MATRIXFLOW_POOL_SQLITE_SOAK_PASS` marker, report SQLite integrity `ok`,
have zero execution errors and digest mismatches, and account for every
submitted task as completed. Artifacts preserve runner inventory and complete
progress logs.

## Boundaries

This is a local-per-runner control-plane endurance test. Eight worker identities
are simulated within each runner; this is not an eight-machine network test.
Reopening a database file tests manager reinitialization against the same
storage, not power-loss durability, external replicated storage, or controller
failover. The previous relay soak already covered a different subsystem.
