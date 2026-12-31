# MatrixFlow Persistent Controller and Job Queue

**Status:** architecture and implementation plan; not yet deployed as a running service.
**Branch:** `matrixflow-persistent-controller-v1`
**Scope:** durable jobs and controller recovery for MatrixFlow workers and autonomous agents.

## Decision

Use a long-running Ubuntu controller as the active control plane and a second Ubuntu host as a warm standby. GitHub Actions runners and other compute workers are disposable execution capacity; they must never be the only place where a job, its state, or its result exists.

Start by reusing the existing Matrix BBS task and worker services rather than creating a parallel scheduler:

- `experiments/matrix_bbs/task_queue.py` already stores tasks in SQLite and implements task creation, worker claims, expiring leases, heartbeats, and result submission.
- `experiments/matrix_bbs/worker_pool.py` already stores worker registrations and expiring worker-capacity leases.
- `experiments/matrix_bbs/bbs.py` exposes authenticated task and worker endpoints.

The existing SQLite database is durable across process and runner restarts **when it is hosted on persistent controller storage**. It is not, by itself, a highly available replicated database. Do not describe the current queue as controller-HA or zero-loss failover.

## Target topology

```text
Human / agent clients
        |
        v
Stable MatrixFlow control endpoint
        |
        +---- Active Ubuntu controller
        |       - authenticated API
        |       - durable job database
        |       - scheduler / lease authority
        |       - audit log and result metadata
        |
        +---- Warm standby Ubuntu controller
                - replicated database state
                - health and replication monitoring
                - no job claims while standby
        |
        +---- MatrixFlow authenticated worker network
                - x86-64 and ARM64 workers
                - ephemeral GitHub runners
                - persistent compute hosts
```

The controller service is long-running. Compute workers may appear, disappear, or be replaced without changing job identity.

## Job lifecycle

Use explicit, auditable states:

`queued -> leased -> running -> checkpointed -> submitted -> verified -> completed`

Failure and recovery transitions:

- A worker that stops heartbeating loses its lease after the configured timeout.
- The job returns to the eligible queue and can be leased by another compatible worker.
- A replacement worker resumes from the latest committed checkpoint, not from unverified local runner files.
- A late worker cannot submit after its lease or controller epoch has been fenced.
- Retries are bounded and recorded. Exhausted jobs become `failed` with a reason; they are not silently discarded.
- Result submission is idempotent by job ID, attempt ID, and lease token.

A job's immutable identity and payload are separate from attempt records, worker identity, checkpoints, and final result. This preserves the history when a job moves between workers.

## Persistence requirements

1. Store the active database on a persistent controller volume, not a GitHub Actions workspace or temporary directory.
2. Enable SQLite WAL mode, foreign keys, busy timeout, and durable transaction settings appropriate to the host filesystem.
3. Back up with SQLite's online backup API or a WAL-aware replication mechanism. Never copy only the main SQLite database file while WAL writes are active.
4. Store large artifacts outside the database in durable object/file storage; record content hashes and immutable references in the database.
5. Test restart recovery by killing and restarting the controller process while jobs are queued and running.
6. Monitor database integrity, free disk space, backup freshness, replication lag, and last successful restore test.

## Warm-standby and split-brain protection

The standby must not accept writes or issue leases while the primary is active. Promotion requires:

1. Detect primary failure using independent health checks, not a single missed worker heartbeat.
2. Fence the old primary (power/network/service fencing or an equivalent exclusive controller lease) before enabling writes on the standby.
3. Verify the standby's database generation and last replicated transaction/checkpoint.
4. Advance a monotonically increasing controller epoch.
5. Promote the standby and resume API/worker routing.
6. Reject old-epoch lease renewals and submissions; workers reconnect and reclaim expired work.

A DNS or endpoint switch alone is not fencing. Never allow two controllers to write independently to separate SQLite copies. The initial SQLite standby replication mode must publish its measured recovery-point objective (RPO); do not claim zero data loss unless synchronous commit replication is implemented and tested. If strict zero-loss failover becomes a requirement, evaluate a replicated database such as PostgreSQL with synchronous replication rather than attempting unsafe file copying.

## Security

- Reuse the existing MatrixFlow authenticated bidirectional transport for controller/worker traffic.
- Keep worker credentials scoped to worker identity and permitted task operations.
- Store only hashes of lease tokens; issue fresh random tokens for each lease.
- Bind lease operations to worker identity, job/attempt identity, expiry, and controller epoch.
- Keep administrative task creation, worker registration, lease control, and result verification separately authorized and audited.
- Do not put long-lived controller credentials in GitHub workflow files or artifacts.

## Delivery stages and acceptance tests

### Stage 0 — reuse and baseline

- Run the existing Matrix BBS task and worker tests on Ubuntu 24.04.
- Confirm task create/claim/heartbeat/submit survives a controller process restart with the same database path.
- Confirm an expired lease can be reclaimed by a different worker and the stale token is rejected.
- Confirm the current worker registry and task queue share the intended persistent database path.

### Stage 1 — persistent primary

- Package the BBS API as a systemd service on a persistent Ubuntu host.
- Use a dedicated service account, restricted filesystem permissions, restart policy, health endpoint, and structured logs.
- Add a backup/restore command and scheduled restore verification.
- Run an end-to-end job while deliberately restarting the API process; no queued job or completed result may disappear.

### Stage 2 — warm standby

- Add authenticated replication and replication-lag metrics.
- Add primary ownership/fencing and controller epochs.
- Exercise primary loss during queued, leased, running, and submitted states.
- Verify standby promotion, worker reconnect, expired-lease reclaim, stale-primary rejection, and result integrity.
- Publish measured failover time and RPO from repeated fault-injection runs.

### Stage 3 — continuous autonomous job service

- Add durable checkpoints and resumable task handlers.
- Add retry policy, per-task deadlines, cancellation, priorities, resource requirements, and idempotency keys.
- Route jobs using worker capabilities, architecture, cache topology, memory, and measured performance.
- Expose consistent human and agent APIs over the same scheduler and audit model.

## Current limitations

- This document does not provision either controller host or create a running service.
- The current SQLite queue has expiring leases, but a full checkpoint/resume contract and replicated active/standby controller are not yet qualified.
- GitHub Actions remains useful for disposable workers and experiments, but it is not the durable controller or job database.
- Cloudflare exposure is intentionally deferred; first qualify internal authenticated controller/worker routing and recovery.

## Immediate next implementation task

Build and test the persistent-primary service around the existing Matrix BBS task queue, then add a fault-injection test suite for process restart and lease recovery. Do not implement standby promotion until fencing and replication semantics are explicit and testable.


## Round-robin hardware pool deployment choice

The deployment target is the existing MatrixFlow round-robin worker pool, not a single hard-coded host. Controller candidates are selected from currently healthy Ubuntu x86-64 and ARM64 pool members. Prefer a high-availability x86-64 host for the active role and a compatible ARM64 host for warm standby when both are healthy; rotate candidates based on availability, health, cache/memory profile, and network reachability. A handoff must preserve the stable service identity while changing the physical host.

The existing `experiments/runner_pool/worker.py` implementation is a hosted-runner presence/packet experiment whose coordination currently uses GitHub issue comments. It is not itself a durable controller transport or a shared filesystem. Therefore the first qualification workflow uses a GitHub Actions artifact as a controlled snapshot-transfer channel between separate x86-64 and ARM64 jobs. This validates backup integrity, restore, task reclaim, stale lease rejection, and result completion across architectures. It does **not** validate live bidirectional replication, continuous service routing, fencing against a partitioned old primary, or zero-loss failover.

### Handoff qualification evidence

- `MatrixFlow Persistent Controller Tests` run validates task persistence after queue reopen, lease expiry/reclaim, stale-owner rejection, and result persistence.
- `MatrixFlow Controller Handoff Qualification` run uses an Ubuntu x86-64 active job to create and back up the SQLite database, then an Ubuntu ARM64 standby job to restore it, reclaim the expired job, reject the old lease, submit a result, and verify completion.
- Until the second job passes, the cross-architecture handoff remains unqualified. Even after it passes, production promotion still requires a real fencing/ownership mechanism and a continuously reachable stable endpoint.

## Round-robin controller ownership integration (experimental)

The BBS HTTP handler now has an opt-in controller-write admission guard. Set
`MATRIXFLOW_REQUIRE_WITNESS=1` and provide `MATRIXFLOW_WITNESS_URL`,
`MATRIXFLOW_WITNESS_SECRET`, `MATRIXFLOW_CONTROLLER_ID`,
`MATRIXFLOW_CONTROLLER_EPOCH`, and `MATRIXFLOW_CONTROLLER_LEASE_TOKEN`.
Every authenticated `POST /api/v1/*` request validates the current owner,
epoch, and lease token with the independent witness. Missing configuration,
a rejected lease, or an unavailable witness rejects the write. Read-only API
requests remain available. The default remains legacy-compatible unless the
operator explicitly enables enforcement.

This guard is a first integration milestone, **not a complete storage fence**.
There is a time-of-check/time-of-use window between witness validation and a
local SQLite commit. If the witness changes owners in that interval, a stale
controller with an isolated local database could still commit locally. Strict
split-brain prevention requires writes to pass through a single fenced write
authority, or a storage layer that checks the monotonically increasing epoch
atomically at commit time. Do not label this as production HA.

The round-robin pool model is: any eligible member may be promoted; one member
is active, another is warm standby, and remaining members are replacement
candidates. The witness must be outside the active controller's failure
domain and retain its own durable authority state. The controller identity is
a pool-member identity, not a permanently assigned machine role.

The job database is still transferred by consistent SQLite backup snapshots
in the current qualification workflow. Continuous replication, lag tracking,
durable commit acknowledgement, and automated promotion/rejoin are not yet
implemented. A machine's local disk must therefore not be treated as the
system's durable queue. The next qualification must measure acknowledged-job
loss (RPO), promotion time (RTO), stale-writer rejection, and standby catch-up
before/after a controller disappears.
