# MatrixFlow Hypercloud demo

This is the first runnable Hypercloud operations surface. It is a **read-only live
observer**, not a simulated topology and not yet the complete Hypercloud control
plane.

## Launch

From the repository root on Ubuntu x86-64 or ARM64:

```bash
python3 experiments/hypercloud/server.py --host 0.0.0.0 --port 8787
```

Open `http://SERVER_ADDRESS:8787/`. For a local-only session use
`--host 127.0.0.1`. The JSON telemetry endpoint is `/api/status`.

Configure the actual MatrixFlow state locations with:

```bash
MATRIXFLOW_POOL_DB=/path/to/pool.sqlite3
MATRIXFLOW_STORAGE_ROOT=/path/to/storage/nodes
```

Or pass `--pool-db` and `--storage-root`. The pool database must use the
schema created by `experiments/hardware_pool/pool_manager.py`. Storage root
contains one directory per node, each with the `index.sqlite3` created by
the distributed storage implementation.

## Evidence rules

* Worker rows come from the live HardwarePool SQLite database. A worker is
  considered online only while its heartbeat is within 45 seconds.
* Task counts and recent events are read from the same pool database.
* Storage nodes are discovered from actual per-node blob index databases.
* The routed-device and agent-service adapters are intentionally reported as
  `not_connected` until those systems expose authenticated live telemetry.
* Missing databases produce `unavailable`; no example workers, links, task
  counts, storage replicas or AI services are invented.
* The dashboard is read-only. It cannot submit tasks, execute commands, mutate
  workers or change storage.

The first release is deliberately safe to expose only on a trusted development
network. Add authentication, TLS termination, CSRF protections for future
write APIs, and network policy before any public deployment.

## Tests

```bash
python3 -m unittest discover -s experiments/hypercloud -p 'test_*.py' -v
```

The tests create temporary SQLite databases and verify that telemetry is
derived from real records and that missing services remain visibly unavailable.

## Next integration stages

1. Connect the dashboard to the authenticated routed-device session and route
   registry telemetry.
2. Add storage placement and replica-health metadata from the storage volume.
3. Add a task submission API that uses HardwarePool leases and an allowlisted
   MatrixFlow FP4 worker capability (no arbitrary shell execution).
4. Run a real multi-worker FP4 job, verify its output, replicate the result and
   retrieve it from a different replica.
5. Add authenticated operator controls only after the read-only view and
   authorization model are qualified.


## Continuous integration

The `MatrixFlow Hypercloud Demo` workflow runs the telemetry contract tests on hosted Ubuntu x86-64 and ARM64 workers and checks that the launch page includes its live API and evidence disclosure.

## Elastic worker pool

Hypercloud can now promote registered warm standby workers when the durable task
queue reaches a configurable backlog threshold, then return to the baseline
active capacity after the queue and all leases remain empty for an idle window.

The pool lifecycle is:

- `active`: eligible to claim new task leases.
- `draining`: cannot claim new tasks, but may complete already-issued leases.
- `standby`: remains registered/connected but cannot claim tasks until promoted.

The active target and pool limits are recorded in the same HardwarePool SQLite
database. The elastic controller reuses the existing worker table, task leases,
and event log; it creates no second worker registry.

### Run the elastic demo

From the repository root:

```bash
python3 experiments/hypercloud/elastic_demo.py
```

The demo creates eight explicitly simulated worker records in a temporary
database, moves from 4 active + 4 standby to 8 active, runs a fixed allowlisted
FP4 vector-add workload through the real pool claim/complete path, verifies
every result, and returns to 4 active + 4 standby. This validates pool policy
and lifecycle transitions, not remote CPU execution across eight machines.

### Enable automatic scaling in the dashboard process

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

The supervisor polls the existing pool database every two seconds by default.
A backlog of four queued tasks triggers promotion toward the configured maximum.
When both queued and leased task counts remain zero for the idle window, the
target returns to the baseline. A ten-second scale cooldown prevents rapid
reversals. The Hypercloud task submission facade also evaluates the scale-up
policy immediately after enqueueing work.

**Important boundary:** standby workers must already be registered and
authenticated on the existing MatrixFlow fabric. Promotion changes their
eligibility to claim tasks; standby does not suspend the operating system or
terminate the worker process. Offline runner/VM acquisition and actual
power-down/deprovisioning require a separately authenticated infrastructure
provider adapter and are not implemented by this milestone. Keep the dashboard
bound to localhost unless authentication and TLS are configured externally.

### Elastic tests

```bash
python3 -m unittest discover -s experiments/hardware_pool -p 'test_elastic_scaler.py' -v
python3 -m unittest discover -s experiments/hypercloud -p 'test_*.py' -v
```

## Eight-worker distributed CPU campaign

A larger qualification suite now uses the existing authenticated
`pool_fabric.py` worker network and HardwarePool task leases. It submits 65
deterministic jobs across FP4 and FP8 byte-cell arithmetic, INT32 GEMM, Mandelbrot rendering,
SHA-256, memory scans, prime sieves, sorting, Monte Carlo sampling and all
16 FP4 Boolean truth tables.

Run the GitHub Actions workflow
`.github/workflows/matrixflow-hypercloud-compute-campaign.yml` manually to
provision one controller plus four Ubuntu x86-64 and four Ubuntu ARM64 workers.
The controller promotes the standby cohort to eight active workers, waits for
fresh worker heartbeats, runs the campaign, verifies every output against a
controller-side reference, returns to 4 active + 4 standby, and then runs the
existing failover and storage-replica qualification.

The workflow stores the controller log, a machine-readable compute report,
preflight test results and individual worker hardware inventories. It uses
the existing MatrixFlow pinned-TLS reverse-link/MuxTunnel path; it does not
create a second networking layer or enable arbitrary shell tasks.

See
`docs/hypercloud/HYPERCLOUD_DISTRIBUTED_COMPUTE_CAMPAIGN.md` for workload
sizes, metrics, run conditions and interpretation. A successful local workload
test is not itself proof of remote scaling: the eight-runner workflow must pass
and all 65 networked task results must be verified.

### Quick FP4 / FP8 comparison

Run `python3 experiments/hardware_pool/fp4_fp8_quick_benchmark.py` to
compare one million deterministic cells through the HardwarePool queue and
worker lease path. It reports per-format compute time, cells per second,
output bytes and verified checksums. In this MatrixFlow benchmark FP4 is a
packed 4-bit symbol and FP8 is an 8-bit byte cell; this is not an IEEE E2M1
versus E4M3/E5M2 floating-point accuracy comparison. See
`docs/hypercloud/HYPERCLOUD_FP4_FP8_QUICK_BENCHMARK.md`.



### Cache-layout and lattice qualification

The campaign now also compares 64 KiB, 512 KiB and 4 MiB deterministic working
sets using linear, 4 KiB tiled and cache-line-interleaved access patterns, plus
two bounded Conway Life lattice workloads. These characterize software access
patterns and working-set scaling; they do not claim hardware cache-miss
counters. See
`docs/hypercloud/HYPERCLOUD_DISTRIBUTED_COMPUTE_CAMPAIGN.md`.


## Image generation pilot

Hypercloud now has an experimental distributed mathematical fractal renderer
and an optional single-GPU Stable Diffusion smoke test. The fractal campaign
uses the existing authenticated eight-worker HardwarePool and assembles
independently verified Mandelbrot tiles into a PNG. The diffusion pilot uses a
separately registered self-hosted NVIDIA GPU runner; the standard hosted
x86-64/ARM64 CPU workers are not assumed to have GPUs.

See `docs/hypercloud/HYPERCLOUD_IMAGE_GENERATION.md` for architecture,
workflow instructions, hardware requirements, output artifacts and limits.
