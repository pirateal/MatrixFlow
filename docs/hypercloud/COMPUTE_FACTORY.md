# MatrixFlow Compute Factory

**Branch:** matrixflow-compute-factory-v1  
**Status:** first executable orchestration layer; isolated from main  
**Runtime:** CPU-first Python 3.12, Ubuntu x86-64 and ARM64

## Purpose

Compute Factory turns a bounded workload into a persistent job, fans it out into
typed worker tasks, tracks each task through the existing Hypercloud pool, and
reduces verified results into one job manifest.

It is a higher-level job/workflow layer. It does not create a second worker
registry, scheduler, lease system, transport or storage engine:

- HardwarePool remains authoritative for worker registration, capability
  matching, active/standby placement, leases, retries, fencing and completion.
- HypercloudControlPlane remains the service allowlist and task submission
  facade.
- Compute Factory adds workload plugins, fan-out/fan-in, durable job records,
  per-job task records, aggregation and a job event timeline.

No arbitrary shell or dynamically imported plugin execution is exposed.

## Included workload plugins

### mandelbrot.render

Splits a bounded image into non-overlapping rectangular tiles. Each tile is
submitted as a compute.mandelbrot.tile task and can be scheduled on any
compatible online worker.

Default request: 320 x 192 pixels, 64-pixel tiles, 96 iterations. The current
worker benchmark returns deterministic per-tile checksums and summary
statistics. Compute Factory verifies each tile against the registered
deterministic reference and checks that all planned rectangles cover the exact
image area.

The result is a tile manifest with per-worker placement, per-tile digest,
pixel coverage, work units and compute time. This initial milestone does not
assemble or store a PNG image; assembled image artifacts are a later storage
integration.

### matrixflow.fp4.logic_fabric

Creates 16 independent tasks, one for each two-input Boolean truth-table
descriptor. It validates all 16 outputs and reduces them to one manifest with
the full evaluation count and task-to-worker distribution.

This is a MatrixFlow workload using the existing CPU worker kernels, not a
physical FPGA deployment.

## Job lifecycle

1. Validate the workload name, bounded parameters, service names, placement
   constraints and retry budget.
2. Create a persistent job row and ordered child-task records.
3. Submit each child through HypercloudControlPlane into the existing
   HardwarePool task queue.
4. Workers claim tasks using the existing finite leases and execute only their
   allowlisted MatrixFlow capabilities.
5. Compute Factory reconciles child states and applies the workload reducer
   when all children complete.
6. The final manifest and job event timeline are persisted in SQLite.

Job states are: submitting, queued, running, completed, failed and
submission_failed. A repeated submission with the same job ID, workload and
normalized parameters returns the existing job rather than enqueueing a
second copy. Reusing an ID with different parameters is rejected.

Worker-loss recovery remains the HardwarePool lease manager's responsibility:
expired or disconnected leases are requeued within the task retry budget.
Compute Factory observes the recovered task and only accepts a final result
after HardwarePool accepts completion from the current valid lease.

## Storage and networking boundaries

Job metadata is stored in a separate SQLite database using WAL and FULL
synchronous mode. Point MATRIXFLOW_FACTORY_DB at a persistent path to retain
the job ledger across process restarts. A database on an ephemeral GitHub
runner is still ephemeral; this does not by itself provide persistence across
runner recycling.

Task payloads and results continue to use the existing bounded HardwarePool
contracts. Workers communicate over the already-authenticated MatrixFlow
pool fabric. Compute Factory does not add a new network listener, external
endpoint, public Cloudflare route, VPN or arbitrary port-forwarding feature.

The current result is a structured manifest. Content-addressed image/model
artifacts and independent replica placement are intentionally left to the
existing distributed-storage integration milestone.

## Run locally

From the repository root, with an existing HardwarePool database and online
authenticated workers:

    python3 experiments/hypercloud/compute_factory.py --pool-db var/hypercloud/pool.sqlite3 catalog

Submit the Mandelbrot tile-map job:

    python3 experiments/hypercloud/compute_factory.py --pool-db var/hypercloud/pool.sqlite3 submit --workload mandelbrot.render --params '{"image_width":320,"image_height":192,"tile_size":64,"max_iter":96}'

Submit the MatrixFlow FP4 logic-fabric job:

    python3 experiments/hypercloud/compute_factory.py --pool-db var/hypercloud/pool.sqlite3 submit --workload matrixflow.fp4.logic_fabric

Inspect or wait for a job:

    python3 experiments/hypercloud/compute_factory.py --pool-db var/hypercloud/pool.sqlite3 status --job-id JOB_ID
    python3 experiments/hypercloud/compute_factory.py --pool-db var/hypercloud/pool.sqlite3 wait --job-id JOB_ID --timeout 900
    python3 experiments/hypercloud/compute_factory.py --pool-db var/hypercloud/pool.sqlite3 list

The factory ledger defaults to var/hypercloud/compute_factory.sqlite3. Set
MATRIXFLOW_FACTORY_DB to move it to a persistent controller volume.

Optional placement constraints are --architecture x86_64 or --architecture
aarch64 and --min-l3-cache-bytes N. The service allowlist remains authoritative.

## Tests and qualification

The tests use the actual HardwarePool SQLite state machine and WorkerRuntime
implementation. They exercise task fan-out, round-robin execution, completion,
result reduction, job persistence across a factory-object restart, idempotent
submission, input bounds, default-deny workload selection and recovery after
an injected worker failure.

The CI workflow runs the Compute Factory and existing HardwarePool/Hypercloud
regression suites on Ubuntu 24.04 x86-64 and ARM64.

This first milestone qualifies the orchestration logic and its integration
with the local pool state machine on both CPU architectures. It does not yet
claim an end-to-end KVM guest deployment, separate physical hosts, persistent
storage through runner recycling, controller failover, a public operator API,
or a fully assembled rendered image.

## Next implementation sequence

1. Connect the factory to the authenticated remote worker sessions in a live
   multi-guest or multi-runner qualification.
2. Add verified content-addressed artifacts and replica-backed output storage.
3. Add the job queue and task distribution panels to the existing Hypercloud
   dashboard.
4. Add explicit VM provisioning profiles for controller, compute, AI and
   storage worker roles, then verify launch, readiness, routing, task exchange,
   artifact retrieval and graceful shutdown as one lifecycle.
5. Only after internal routing and authentication are qualified, expose a
   separately authenticated operator endpoint through Cloudflare.
