# MatrixFlow Autonomous Hardware Pool Manager

**Branch:** `matrixflow-hardware-pool-remote-v2`  
**Implementation:** `experiments/hardware_pool/pool_manager.py`  
**Qualification:** `experiments/hardware_pool/test_pool_manager.py`  
**Latest CI:** [run 52908014771 — SUCCESS](https://github.com/pirateal/MatrixFlow/actions/runs/52908014771)

## Purpose

Provide the durable control-plane state machine for a changing pool of
independently acquired machines. It is deliberately separate from transport:
authenticated MatrixFlow networking adapters call the manager only after
worker identity has been verified. It does not open a listener or expose a
new network protocol.

## Default pool policy

- Four active worker slots.
- Four warm standby slots.
- Further registrations are rejected when both pools are full.
- A worker's inventory and capabilities are recorded at registration.
- Standby workers are promoted when an active worker misses its heartbeat
  deadline and an active slot becomes available.
- Workers can reconnect using their stable worker ID.
- Task scheduling is capability-aware and can require an exact CPU
  architecture and minimum guest-visible L3 cache capacity.

The capacities and timing values are configurable. Defaults are a 45-second
heartbeat timeout and a 60-second task lease.

## Durable task lifecycle

SQLite uses WAL journaling, FULL synchronous commits, and immediate write
transactions for admission and task claiming. Task states are:

`queued -> leased -> completed`

A worker failure or lease expiry returns a task to `queued` until its bounded
attempt count is exhausted, after which it becomes `failed`. Each lease uses
a fresh cryptographically random token. Completion and failure require the
matching worker ID, task ID and unexpired lease token; stale workers cannot
complete a task after reassignment. An append-only event table records
registration, reconnection, heartbeat, promotion, submission, leasing,
recovery and completion/failure transitions.

The scheduler only leases work to online active workers. Warm standby workers
do not consume tasks until promoted. Requirements currently support exact
architecture and minimum L3 cache bytes; capability matching is mandatory.

## Run and test

From the repository root:

```bash
python3 experiments/hardware_pool/pool_manager.py --db /tmp/matrixflow-pool.sqlite3
PYTHONPATH=experiments/hardware_pool python3 -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v
```

The manager is a Python library and status CLI, not yet a continuously running
controller service. CI run 52908014771 passed the complete hardware-pool unit
suite (including concurrent claim and database-restart tests), the local
remote-worker integration test, and independent Ubuntu x86-64 and ARM64
worker qualification. The SQLite database must live on storage with correct
local filesystem locking semantics; do not put a live WAL database on an
arbitrary network filesystem.

## Current boundary and next integration

The manager now provides durable registry, task state, leasing, retries,
heartbeat expiry, promotion and audit history. The prior remote-worker
qualification proves two machines can exchange FP4 work over the existing
authenticated reverse-link fabric.

The next engineering step is to connect worker registration, periodic
heartbeats, task claim/result and inventory refresh to that existing transport.
Then run an eight-node qualification (four active plus four warm standby),
kill an active worker, prove standby promotion, and verify leased-task recovery
and exactly one accepted completion. This build does not yet automatically
acquire hosted runners, keep ephemeral GitHub runners alive, or implement
controller process failover.
