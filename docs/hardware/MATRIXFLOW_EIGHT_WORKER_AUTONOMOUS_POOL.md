# MatrixFlow Eight-Worker Autonomous Hardware Pool

**Branch:** \`matrixflow-hardware-pool-remote-v2\`  
**Control plane:** \`experiments/hardware_pool/pool_manager.py\`  
**Fabric adapter:** \`experiments/hardware_pool/pool_fabric.py\`  
**Workflow:** \`.github/workflows/matrixflow-eight-worker-pool.yml\`

## What this build adds

The pool manager is now connected to the existing MatrixFlow authenticated
reverse-link transport. It does not introduce a second network fabric or
public worker listener. Each runner opens one outbound WebSocket ingress
connection, authenticates over pinned inner TLS, then maintains a MuxTunnel
session. A single bounded \`pool-control\` stream carries registration,
heartbeat, task claim, completion and failure messages.

The controller binds every control stream to the worker identity already
authenticated by the reverse-link handshake. The worker cannot select another
worker's identity in its RPC payload. The controller passes the authenticated
identity directly into the SQLite manager.

## Eight-runner qualification topology

The hosted qualification starts:
- One controller runner with an ephemeral Cloudflare Quick Tunnel.
- Four Ubuntu 24.04 x86-64 workers.
- Four Ubuntu 24.04 ARM64 workers.
- Four active slots and four warm-standby slots.

The manager assigns roles based on admission order. Role is recorded by the
controller; the workers heartbeat and only claim tasks while their role is
active. Standby workers remain connected and send heartbeats without claiming
work.

## Task protocol

Each control frame is a length-prefixed JSON object, limited to 64 KiB.
Operations are \`register\`, \`heartbeat\`, \`claim\`, \`complete\`, and \`fail\`.
Task leases are random, time-limited and bound to the authenticated worker,
task ID and lease token. The manager stores task state and audit events in
SQLite WAL mode.

A task may specify \`initial_worker_id\` to select its first executor. This
affinity applies only to the first lease; after a worker loss, the task can be
claimed by any compatible active worker. This supports a deterministic
failover qualification without pinning a recovered task to the failed node.

## Failure-injection qualification

The workflow deliberately drops one active worker immediately after it claims
its assigned FP4 task. The controller waits for its heartbeat timeout, marks
the worker offline, recovers the lease, promotes a warm standby, and schedules
the task again. The replacement worker must complete the task with the
expected SHA-256 digest. The other three active workers complete their own
targeted tasks. The controller asserts:
- Eight distinct worker identities registered.
- Four active and four standby workers initially.
- The injected worker becomes offline.
- A standby is promoted into an active slot.
- The abandoned task is attempted at least twice and completed by a different
  worker.
- All four FP4 results match their independently calculated SHA-256 digests.

Fault injection is explicitly enabled only by the qualification workflow. It
is not a normal worker execution mode.

## Run locally

\`\`\`bash
PYTHONPATH=experiments/hardware_pool:experiments/network_node \
  python -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v

PYTHONPATH=experiments/hardware_pool:experiments/network_node \
  python experiments/hardware_pool/pool_fabric.py --help
\`\`\`

Run the hosted qualification from the GitHub Actions workflow
\`MatrixFlow Eight-Worker Autonomous Hardware Pool\` using
\`workflow_dispatch\`.

## Security and operational boundaries

- Existing MatrixFlow worker authentication, GitHub run/job identity checks,
  pinned inner TLS, MuxTunnel and controller route policy are reused.
- Cloudflare is only temporary reachability ingress; it is not the worker
  identity authority or task scheduler.
- No Tailscale, arbitrary shell, arbitrary TCP proxy or remote host command
  execution is exposed.
- Worker control RPCs are accepted only on an already authenticated MuxTunnel
  session and are bound to its authenticated source worker.
- The controller binds the pool-control stream to a local socket pair; no new
  listening port is added for the control protocol.
- The SQLite database is durable across controller process restarts only while
  its backing disk remains available. GitHub-hosted runner disks are
  ephemeral, so this qualification does not prove persistence across runner
  replacement.
- Controller failover, automatic runner acquisition/replacement, permanent
  ingress, and a continuously running service on owned machines remain future
  work.

## Next qualification

Next, replace the short-lived Actions artifact handoff with a production-grade durable state backend or replicated journal, then qualify repeated controller/worker cycling and lease recovery under longer outages. Only after durable state and service lifecycle are established should the pool manager be connected to automated hardware acquisition and warm-standby replacement.


## Hosted eight-worker qualification PASSED — 2026-12-31

[GitHub Actions run 52909370328](https://github.com/pirateal/MatrixFlow/actions/runs/52909370328)
completed successfully. All 12 jobs passed:
- Local pool manager and control-RPC preflight.
- Ubuntu x86-64 and Ubuntu ARM64 cross-architecture qualification.
- One controller and all eight independent worker jobs.

The run authenticated eight distinct workers over the existing MatrixFlow
reverse-link fabric. Initial admission produced four active workers and four
warm standbys. The test deliberately disconnected active worker
\`pool-worker-2\` immediately after it claimed its FP4 task. The controller
detected the missed heartbeat, recovered the lease, promoted standby
\`pool-worker-3\`, and required that promoted worker to complete the recovered
task. The task completed on attempt 2 with the expected SHA-256 digest.
The three other active workers each completed their assigned FP4 task on
attempt 1. All four output digests matched the controller's independent
reference calculation.

Observed result:
- Dropped worker: \`pool-worker-2\`.
- Promoted standby: \`pool-worker-3\`.
- Recovered task: \`pool-fp4-1\`, attempt 2, executed by \`pool-worker-3\`.
- Remaining tasks: \`pool-fp4-2\`, \`pool-fp4-3\`, \`pool-fp4-4\`, all attempt 1.
- Final pool: four active online, three standby online, one failed worker offline.
- Every worker job exited successfully, including the intentionally disconnected
  worker and all seven surviving workers.

This qualifies an eight-runner, mixed x86-64/ARM64 pool for authenticated
registration, heartbeats, task claiming, FP4 execution, lease recovery and
warm-standby promotion. It does not qualify persistent state across hosted
runner replacement: the controller's SQLite database still resides on the
ephemeral controller runner.


## Controller restart state tests — 2026-12-31

Added `experiments/hardware_pool/test_controller_restart.py` to exercise
replacement-controller semantics against the SQLite state store:

- A completed task remains completed, with its exact result and attempt count,
  after a new `HardwarePool` instance opens the same database file.
- A task leased by a worker that goes silent is recovered when the replacement
  manager evaluates the persisted state.
- A still-connected warm standby is promoted, and it can claim the recovered
  task using a fresh lease token. The stale token is not reused.

Cross-architecture CI run
[52909971278](https://github.com/pirateal/MatrixFlow/actions/runs/52909971278)
passed local preflight and both Ubuntu x86-64 and ARM64 test jobs.

**Scope boundary:** this validates SQLite-backed process replacement on a
shared database file. It is not yet a full remote controller takeover. The
next step is to checkpoint and transfer the database through a same-workflow
artifact, launch a generation-2 controller, and make all workers discover and
re-authenticate to the new generation. GitHub Actions artifacts are test
handoff only, not production-grade durable storage.


## Separate-runner controller takeover PASSED — 2026-12-31

[GitHub Actions run 52911253576](https://github.com/pirateal/MatrixFlow/actions/runs/52911253576)
completed successfully. This qualification used distinct GitHub-hosted runners
for controller generation 1 and controller generation 2.

Generation 1:
- Started the mixed-architecture eight-worker pool.
- Deliberately disconnected active worker `pool-worker-4` after task claim.
- Recovered `pool-fp4-1` on promoted standby `pool-worker-2`, attempt 2.
- Completed all four initial FP4 tasks with independently checked SHA-256 digests.
- Closed controller sessions, checkpointed SQLite WAL, and uploaded the database
  as the `matrixflow-controller-state-g1` workflow artifact.

Generation 2:
- Ran on a separate hosted runner with a new process, TLS certificate, and
  Cloudflare Quick Tunnel endpoint.
- Downloaded and reopened the generation-1 SQLite artifact.
- Published rendezvous generation 2.
- All eight worker jobs reconnected and registered a second time; all eight
  worker jobs completed successfully.
- Restored a pool with four active and four standby workers online.
- Verified the four generation-1 task results remained completed and their
  stored digests were unchanged.
- Submitted and executed a new FP4 task,
  `pool-fp4-after-controller-takeover`, on `pool-worker-4`, attempt 1, with
  SHA-256 `520a689157bc8f346fae00633df51667c09c1b42629ca37a5cb6a112400776d7`.

The eight worker logs each contain two successful registration records,
confirming generation-1 and generation-2 authentication. The worker deliberately
dropped during generation 1 also reconnected to generation 2.

Additional state-machine protection:
- Existing worker roles are rebalanced on rejoin so historical promotions do
  not exceed the four-active/four-standby capacity.
- Successful task completion is idempotent for the same authenticated worker
  and identical result; conflicting duplicate completions are rejected.
- Local preflight and both x86-64 and ARM64 test jobs passed.

**Durability boundary:** the database crossed a real hosted-runner boundary
through a GitHub Actions artifact retained for one day. This proves replacement
runner restoration for the qualification, not a permanent database service or
indefinite storage guarantee. A durable external backend/replicated journal is
still required for production operation.
