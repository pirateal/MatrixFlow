# Hypercloud Elastic Worker Pool

**Status:** Implemented experimental capability on `matrixflow-hypercloud-foundation-v1`.
The implementation automates role changes for already registered workers. It is
not yet a VM/runners provisioning or power-management service.

## Objective

Keep a baseline pool available for ordinary work while temporarily increasing
active task-claim capacity when the queued workload grows. After the backlog is
gone and all active leases have completed, return burst workers to warm standby.

The first target topology is four baseline active workers plus four warm
standbys. A large queue may raise the active target to eight; the target then
returns to four after an idle window.

## Components

- `experiments/hardware_pool/pool_manager.py`: remains the authoritative
  SQLite worker registry, task queue, lease manager and event log. It now
  exposes `set_active_capacity()` and persists the desired active target in
  `pool_settings`.
- `experiments/hardware_pool/elastic_scaler.py`: evaluates queue pressure,
  scale cooldown and idle-drain policy. It reuses HardwarePool state.
- `experiments/hypercloud/control_plane.py`: evaluates scale-up policy after
  task submission and includes elastic state in its status snapshot.
- `experiments/hypercloud/server.py`: optionally runs a periodic elastic
  supervisor and reports capacity telemetry.
- `experiments/hypercloud/web/index.html`: displays active, standby and
  draining worker counts and whether the supervisor is enabled.
- `experiments/hypercloud/elastic_demo.py`: runs a bounded, deterministic
  lifecycle demonstration with simulated worker identities.

No new transport, worker registry, task database or shell-execution mechanism
is introduced.

## Worker lifecycle

| Role | Claims new work? | Existing lease may finish? | Meaning |
|---|---:|---:|---|
| `active` | Yes | Yes | Normal task-eligible worker |
| `draining` | No | Yes | Removed from new placement while in-flight leases finish |
| `standby` | No | N/A | Registered warm worker awaiting promotion |
| offline status | No | Lease is recovered | Heartbeat has expired or worker disconnected |

When capacity increases, eligible `draining` workers are reactivated first,
then standby workers are promoted. When capacity decreases, promoted workers
are selected for demotion before baseline workers. Idle workers become standby
immediately. Workers holding leases become `draining`, so their accepted work
is not cancelled and they cannot claim additional tasks. Once a draining
worker has no leased tasks, the pool moves it to standby.

The controller rejects active targets outside 1..maximum pool capacity. Worker
admission is bounded by the configured total capacity.

## Initial policy

Defaults are deliberately conservative and configurable:

| Policy | Default |
|---|---:|
| Baseline active capacity | 4 |
| Maximum active capacity | 8 |
| Scale-up queue threshold | 4 queued tasks |
| Scale-down idle window | 30 seconds |
| Scale cooldown | 10 seconds |
| Supervisor poll interval | 2 seconds |

Scale-up is triggered when the number of queued tasks reaches the threshold.
The first implementation uses a simple burst-to-maximum policy rather than an
unqualified predictive scheduler.

Scale-down begins only after both queued and leased task counts are zero for
the complete idle window. If new work arrives during the idle window, that
timer is reset. A cooldown limits rapid reversals.

The active target is persisted in the same SQLite database. On the next pool
operation after controller restart, the stored target is reconciled against
current worker roles. Heartbeat expiry and task lease recovery continue to be
handled by the existing HardwarePool state machine.

## Run the demo

From the repository root:

```bash
python3 experiments/hypercloud/elastic_demo.py
```

The default demo uses a temporary database and creates eight clearly named
simulated worker records. It demonstrates:

1. Initial 4-active / 4-standby registration.
2. A queue burst that promotes all eight registered workers.
3. Fixed allowlisted FP4 vector additions executed through HardwarePool
   claim/complete leases.
4. Independent reference comparison for every output.
5. Idle detection and return to 4-active / 4-standby.

The demo does **not** claim that eight remote CPUs executed the workload. It
validates orchestration, lease acceptance, checksums and lifecycle policy in a
local process. Real remote scaling still needs a multi-runner qualification
using the authenticated reverse-link/MuxTunnel worker fabric.

## Enable the supervisor

The dashboard remains read-only unless the supervisor is explicitly enabled:

```bash
python3 experiments/hypercloud/server.py \
  --host 127.0.0.1 --port 8787 \
  --pool-db /path/to/pool.sqlite3 \
  --enable-elastic-scaling \
  --base-active-workers 4 \
  --max-active-workers 8 \
  --scale-up-queue-threshold 4 \
  --scale-down-idle-seconds 30
```

The supervisor updates worker roles in the existing pool database. Worker
processes must already be running, authenticated, and registered. A standby
worker is warm and connected but ineligible to claim tasks until promoted.

The server binds to localhost by default. Do not expose this development
dashboard on an untrusted network; the existing dashboard is not an
authenticated public control surface.

## What this milestone does not do

- It does not start a new GitHub-hosted runner or cloud VM.
- It does not stop, suspend, or deprovision an operating system.
- It does not provision credentials or change network routes.
- It does not yet estimate task runtime or use CPU utilization / cache pressure
  for predictive scaling.
- It does not prove multi-host throughput or remote result scaling.

Those capabilities require a separate provider lifecycle adapter, explicit
resource budgets, authenticated provisioning permissions, and end-to-end
multi-worker fault tests. Until then, "scale" means activating or releasing
task-claim capacity among existing registered warm workers.

## Qualification

Run the elastic lifecycle tests on Linux x86-64 and ARM64:

```bash
python3 -m unittest discover -s experiments/hardware_pool -p 'test_elastic_scaler.py' -v
python3 -m unittest discover -s experiments/hypercloud -p 'test_*.py' -v
python3 experiments/hypercloud/elastic_demo.py --json
```

Acceptance requires:

- bounded 4-to-8 scale-up and no over-admission;
- no new task claims by draining or standby workers;
- existing leases remain completable during drain;
- a later scale-up can cancel a pending drain;
- return to baseline only after queue, leases and idle timeout criteria pass;
- target capacity survives controller restart;
- dashboard capacity numbers match the real SQLite worker roles.
