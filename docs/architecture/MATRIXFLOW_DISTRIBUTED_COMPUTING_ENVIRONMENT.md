# MatrixFlow Distributed Computing Environment (MF-DCE)

## First implementation milestone: swarm resource accounting

Branch: `matrixflow-distributed-environment-v1`

MF-DCE turns the existing MatrixFlow hardware pool into one logical, observable
compute environment. The first milestone is a read-only aggregate resource
view built directly from authenticated worker inventory and the durable
`HardwarePool.snapshot()` state. It does not introduce another transport,
scheduler, or worker identity system.

## Existing components reused

- `experiments/hardware_pool/worker.py`: guest-visible CPU, architecture,
  cache, RAM, storage, network-interface and accelerator-tool inventory.
- `experiments/hardware_pool/pool_manager.py`: SQLite worker registry,
  active/standby roles, heartbeat state, durable task queue and event history.
- `experiments/hardware_pool/pool_fabric.py`: registration, heartbeat, task
  claim and result RPC over the existing authenticated MatrixFlow reverse-link
  and MuxTunnel fabric.
- Existing MatrixFlow networking and typed-kernel graph work remain the
  communications and computation foundations.

## Resource view

`resource_view.py` aggregates:

- Registered, online, active, standby and unavailable worker counts.
- Logical CPU counts and guest-visible physical RAM totals/available amounts.
- Root filesystem capacity and free space.
- Architecture-specific CPU/RAM subtotals.
- Cache-domain counts and reported capacity by cache level/type.
- Existing global task queue counts and per-worker inventory rows.

Run it against the controller's existing pool database:

```bash
PYTHONPATH=experiments/hardware_pool python experiments/hardware_pool/resource_view.py \
  --db /path/to/matrixflow-pool.sqlite3
```

The JSON output is intended as the stable read model for a future local API
and MatrixFlow control-center dashboard.

## Accounting and hardware boundaries

The aggregate is a **distributed capacity view**, not a claim that Linux has
one local machine or one coherent shared-memory address space.

- CPU totals represent schedulable logical CPUs across online workers.
- RAM totals are the sum of guest-visible RAM on online workers. Remote RAM
  remains remote; applications must use explicit data placement and transfer.
- Active and standby totals are reported separately. Standby capacity exists
  for failover and must not be counted as simultaneously active execution.
- Cache capacities are shown as separate worker cache domains. They are not
  one pooled cache and cache topology may be incomplete in a virtualized guest.
- Offline workers are excluded from online capacity.
- GitHub-hosted runner inventory is guest-visible and ephemeral. It must not
  be presented as bare-metal host capacity or durable storage.

## Scheduling and memory direction

Keep the current SQLite task lease manager as the initial scheduler and
preserve capability allowlists, architecture/cache requirements, leases,
retries and audit events. The next layer should add explicit per-worker
resource reservations and backpressure, then a content-addressed distributed
object store with owner/location/version/hash metadata and explicit fetch,
replication and eviction. Never emulate transparent coherent RAM over this
network fabric.

Ray documentation provides a useful comparison: its object references identify
remote immutable objects, with an object store on each node; a missing local
object is fetched from another node. This is a useful model for data placement,
not a reason to replace MatrixFlow's fabric or pool manager.
Slurm's heterogeneous job support is a useful reference for later multi-node
resource requests, but the first implementation keeps the MatrixFlow pool
manager authoritative.

## Qualification

The resource aggregation tests use a synthetic 8-worker topology to verify
32 logical CPUs and 128 GiB of guest-visible RAM are accounted correctly,
with four active and four standby workers. This is a deterministic accounting
fixture, not a claim that eight hosted runners are currently connected or
provide those exact resources.

The workflow also runs the hardware-pool test suite and collects actual
inventory independently on Ubuntu x86-64 and ARM64. A green local or
cross-architecture test does not by itself prove an eight-runner live pool.

## First hosted qualification result — 2026-12-31

Workflow run [52941166760](https://github.com/pirateal/MatrixFlow/actions/runs/52941166760)
completed successfully.

- The complete hardware-pool and resource-view unit suite passed: 29 tests.
- Ubuntu 24.04 x86-64 inventory passed: 4 logical CPUs and 16,760,320,000
  bytes of guest-visible RAM (about 15.61 GiB).
- Ubuntu 24.04 ARM64 inventory passed: 4 logical CPUs and 16,715,812,864
  bytes of guest-visible RAM (about 15.57 GiB).
- Both guests reported four CPU-cache entries in the worker inventory.

This run qualifies the resource read model and confirms inventory collection on
both target architectures. It ran one x86-64 and one ARM64 runner, not the
eight-worker fabric. The measured sample therefore does not prove a live
32-vCPU/approximately-128-GiB swarm; the 8-node arithmetic is only a synthetic
unit-test fixture until all eight workers register together.

## Second milestone: read-only control center

The second milestone adds a standard-library HTTP service and browser dashboard:

- `experiments/hardware_pool/control_center.py` serves the read-only resource
  API at `/api/v1/resources`, a health endpoint at `/healthz`, and the
  dashboard at `/`.
- `experiments/hardware_pool/dashboard.html` refreshes the aggregate worker,
  CPU, RAM, architecture, active/standby and task-queue view every five seconds.
- The API opens the SQLite database in read-only mode and does not call the pool snapshot/recovery state machine. It does not create another
  worker registry or networking transport.
- GET-only behavior is enforced; POST, PUT and DELETE are rejected.
- The default bind is loopback. Remote binds require explicit
  `MATRIXFLOW_DASHBOARD_ALLOW_REMOTE=1` and a bearer token. For remote access,
  place it behind an authenticated TLS endpoint or access it through the
  existing MatrixFlow network fabric; do not expose the development HTTP
  listener directly to the public internet.

Start on the controller host:

```bash
PYTHONPATH=experiments/hardware_pool python experiments/hardware_pool/control_center.py \
  --db /path/to/matrixflow-pool.sqlite3 --host 127.0.0.1 --port 8766
```

Open `http://127.0.0.1:8766/` on that host. For authenticated private-LAN
binding only, set a long random `MATRIXFLOW_DASHBOARD_TOKEN`, set
`MATRIXFLOW_DASHBOARD_ALLOW_REMOTE=1`, and pass an explicit private interface
address. The bearer token is not a substitute for TLS.

The dashboard is intentionally read-only in this milestone. Task submission,
worker controls and remote desktop sessions are separate future interfaces
that must use the existing authenticated MatrixFlow control plane.

Qualification adds HTTP tests for authentication, resource JSON, dashboard
delivery and disabled mutation methods.

A regression test ensures dashboard resource reads never call the pool's mutating `snapshot()` method; heartbeat expiry and task-lease recovery remain owned by the pool manager's normal control path.
