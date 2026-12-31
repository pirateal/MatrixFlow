# MatrixFlow Hardware Pool Worker Runtime — Pilot

This first pilot provides one lightweight runtime for Ubuntu x86-64 and ARM64.

## Included

- Read-only CPU architecture/model/features, logical CPU, guest-visible cache,
  memory, root storage, network interface and basic NVIDIA-tool inventory.
- Worker identity, ready state and heartbeat record.
- Default-deny capability set.
- Read-only system.inspect task.
- Bounded fp4.vector_add task (maximum 65,536 FP4 cells), packed output,
  carry count and SHA-256 digest.
- In-process worker registry and capability-aware selection by architecture
  and minimum L3 cache.
- Standard-library-only tests; no external services, credentials, GPU or model.

## Run

From the repository root:

    python3 experiments/hardware_pool/worker.py --inventory-only
    PYTHONPATH=experiments/hardware_pool python3 -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v

The worker is currently a runtime/library pilot, not yet a persistent daemon.
It does not install packages, modify host configuration, open inbound ports,
or execute arbitrary shell/Python code.

## Reuse the existing network

Do not introduce a second networking stack. The next integration step is to
carry worker registration, heartbeat, task lease, result and audit messages
over MatrixFlow's existing authenticated outbound reverse-link and
multiplexed transport. Relevant components include:

- experiments/network_node/ — outbound authenticated TLS reverse-control node.
- experiments/network_node/tcp_mux.py and tcp_mux_fabric.py — bounded
  multiplexed transport.
- experiments/network_node/virtual_port_map.py — registered service routing.
- experiments/agent_network/protocol.py, policy.py and worker.py — versioned
  task validation, default-deny policy and worker boundary.

No Tailscale, public ingress, arbitrary proxying or general-purpose remote shell
is introduced.

## Qualification boundary

Green unit tests prove local runtime behaviour only. The CI workflow runs the
same suite on independent Ubuntu x86-64 and ARM64 hosted workers and records
each machine's inventory. This is not yet proof of remote dispatch, durable
queues, continuous daemons or controller failover.


## Durable autonomous pool manager

`pool_manager.py` adds a SQLite-backed control-plane state machine with four
active and four warm-standby slots by default. It records worker inventory and
capabilities, tracks heartbeats, promotes standby workers when active workers
go stale, schedules capability/architecture/L3-compatible tasks, and issues
cryptographically random task lease tokens. Expired leases are recovered;
bounded retries and an append-only event audit are persisted across process
restarts.

Run the manager status CLI:

    python3 experiments/hardware_pool/pool_manager.py --db /tmp/matrixflow-pool.sqlite3

Run the complete suite, including pool-manager tests:

    PYTHONPATH=experiments/hardware_pool python3 -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v

The manager remains a SQLite-backed library/CLI, but authenticated worker registration, heartbeat, claim and result messages are now carried by `pool_fabric.py` over the existing MatrixFlow reverse-link transport. See `docs/hardware/MATRIXFLOW_EIGHT_WORKER_AUTONOMOUS_POOL.md`.


## Eight-worker autonomous pool

`pool_fabric.py` connects the SQLite pool manager to the existing authenticated
MatrixFlow reverse-link fabric. Workers register hardware inventory and
capabilities, heartbeat, claim leased tasks, and return results over a single
bounded control stream. The controller binds RPC identity to the authenticated
MuxTunnel source worker.

The hosted workflow `.github/workflows/matrixflow-eight-worker-pool.yml`
starts four Ubuntu x86-64 and four Ubuntu ARM64 workers, then deliberately
drops one active worker after a task claim. It verifies heartbeat expiry,
lease recovery, standby promotion, reassignment, and exact FP4 output digests.

Run local protocol and manager tests:

    PYTHONPATH=experiments/hardware_pool:experiments/network_node python -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v

See `docs/hardware/MATRIXFLOW_EIGHT_WORKER_AUTONOMOUS_POOL.md` for the protocol,
security boundaries, hosted qualification, and remaining durability work. A
separate-runner controller takeover is now qualified using a checkpointed
SQLite database transferred as a short-lived GitHub Actions artifact; this is
a test handoff, not a production durable-storage service.


Eight-worker remote failover qualification is now enabled for this branch. The
dedicated workflow starts the four x86-64 and four ARM64 worker cohort and
injects one active-worker loss after task claim. Do not call this qualified
until the controller prints `MATRIXFLOW_EIGHT_WORKER_FAILOVER_PASS`.


Failover refinement: recovery tasks can be constrained to a worker that has
actually been promoted from warm standby. The eight-node test now requires the
abandoned task to complete on that promoted worker, not merely on any surviving
active worker. Workers also treat the controller's end-of-run stream closure as
normal shutdown rather than reporting a broken-pipe failure.


The failover recovery assertion now requires the abandoned FP4 task to be
executed by the worker whose `promoted_at` records a standby-to-active
transition. A controller-initiated Mux shutdown is treated as a normal worker
exit after the control stream closes.


Hosted qualification passed: [run 52909370328](https://github.com/pirateal/MatrixFlow/actions/runs/52909370328).
All eight workers authenticated across four x86-64 and four ARM64 runners.
The test dropped active `pool-worker-2`, promoted standby `pool-worker-3`,
recovered the abandoned FP4 task on that promoted worker, and verified all
four FP4 result digests. All 12 workflow jobs passed. SQLite still resides on
the ephemeral controller runner; persistent state across controller
replacement is not yet qualified.


## Separate-runner controller takeover

[Qualification run 52911253576](https://github.com/pirateal/MatrixFlow/actions/runs/52911253576)
passed. Generation 1 and generation 2 ran on separate GitHub-hosted controller
runners. Generation 1 checkpointed and uploaded SQLite state; generation 2
downloaded and restored it, published a higher rendezvous generation, and
accepted all eight workers reconnecting and registering again. The four
completed FP4 tasks retained their results, and a new FP4 task completed after
takeover. Each of the eight worker jobs logged two registrations.

The manager now enforces the four-active/four-standby limit during rejoin and
accepts an identical duplicate completion from the same worker idempotently,
while rejecting a conflicting result. Local preflight, x86-64, ARM64, both
controller jobs and all eight worker jobs passed.

The artifact is retained for one day for qualification only. Production still
needs a durable external state backend or replicated journal; hosted runner
disks and short-lived workflow artifacts are not permanent storage.


## Integration-branch takeover qualification

The eight-worker controller-generation takeover workflow is enabled for this integration branch. A push commit whose message contains `[eight-worker-pool]` starts the complete qualification: four Ubuntu x86-64 workers, four Ubuntu ARM64 workers, generation-one controller, SQLite state handoff, and generation-two controller takeover. This qualification is intentionally separate from the lightweight pull-request preflight. The Actions artifact is temporary test handoff only, not production durability.
