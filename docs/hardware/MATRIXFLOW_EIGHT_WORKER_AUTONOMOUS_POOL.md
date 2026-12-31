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

After the eight-runner run passes, extend the controller into a restartable
service with a durable external database or replicated journal, add reconnect
and idempotent task replay tests, then qualify controller replacement without
losing worker registration or task state. Only after that should the pool
manager be connected to automated hardware acquisition and warm-standby
replacement.


## Implementation checkpoint — remote qualification queued

The first integrated implementation is committed. Local-preflight and cross-architecture
checks run on pushes to this branch. The full eight-runner test uses the
\`[eight-worker-pool]\` commit marker (or manual workflow dispatch), so ordinary
code pushes do not unexpectedly allocate eight hosted runners. The test uses
one controller, four x86-64 workers and four ARM64 workers.

Do not treat the integration as hosted-qualified until the workflow logs show
\`MATRIXFLOW_EIGHT_WORKER_FAILOVER_PASS\` and all eight worker jobs complete
successfully. A passing syntax/unit suite alone does not prove the remote
control stream or failover path.
