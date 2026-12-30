# MatrixFlow High-Cache Development Fabric

**Project branch:** `matrixflow-high-cache-dev-fabric-v1`  
**Foundation:** `mf-avx2-communication-unit`  
**Status:** Phase 1 candidate-acquisition and reproducible compute validation

## Objective

Build a repeatable, CPU-first development environment from GitHub-hosted Linux runners, prioritising hosts that expose a large shared last-level cache (L3). The initial preferred node class is the Intel Xeon 6975P-C runner previously observed with **491,520 KiB (480 MiB) shared L3**.

The four-node target is four independently qualified workers, preferably 480 MiB L3 each (1,920 MiB aggregate local L3); the initial qualification floor is 256 MiB per worker. Ubuntu x86-64 comes first, with ARM64 compatibility retained as a separate validation lane.

The aggregate is a sum of four physically separate local caches. It is not a single coherent or remotely addressable cache. Each worker owns its local hot working set; MatrixFlow transfers explicit tiles, descriptors and results between workers.

## Why this is a development environment

The fabric is intended to shorten MatrixFlow's engineering loop by running independent compile, correctness, performance and architecture experiments in parallel. The coordinator compares outputs, selects the strongest hardware candidates, and records topology and benchmark data to make experiments reproducible.

The first workload is CPU-only: interrogate topology and ISA; measure cache-sized streaming and dependent-load behaviour; compile and run MF-DRP self-tests; compile and run the programmable graph runtime and FP4 example; aggregate candidate metadata and compare output checksums.

## Phase plan

### Phase 1 — candidate acquisition and correctness

The `matrixflow-high-cache-dev-fabric.yml` workflow samples 12 Ubuntu 24.04 runner allocations. Each candidate runs the same CPU probe and FP4 graph validation, then uploads a compact report. The coordinator ranks candidates by unique reported L3 capacity and verifies identical graph checksums.

The 256 MiB threshold is a qualification floor, not a promise that GitHub will supply four matching hosts. A 480 MiB observation is recorded separately as the preferred node class. The workflow reports honestly when fewer than four qualifying candidates are available.

### Phase 2 — four-worker live cohort

The dedicated `.github/workflows/matrixflow-high-cache-live-fabric.yml` workflow now combines the high-cache project with the already-qualified internal networking implementation from `matrixflow-internal-network-secure-v1`. It runs local TLS/Mux/TUN tests first, then starts one controller and four simultaneous worker jobs. Each worker records its CPU/cache topology and must expose at least 256 MiB unique L3 before joining the overlay. The secure overlay then checks all peer routes and the distributed lattice test.

The first live-cohort gate is 256 MiB per worker because the 12-candidate acquisition run found four such workers, but only two at 480 MiB. A 480 MiB-only cohort remains a preferred follow-up experiment and must not be claimed until four matching workers overlap in time. The workflow is manually dispatched to avoid accidental runner-pool consumption.

GitHub-hosted runners are ephemeral; this is a temporary live cohort, not a permanent server pool. The Phase 1 artifact aggregation is store-and-forward and is **not** proof of live networking.

### Phase 3 — cache-aware MatrixFlow execution

Partition FP4 graph/netlist work into deterministic tiles. Keep each tile's hot state local to its worker; send only required inputs, descriptors and results. Sweep working-set sizes and compare one-, two- and four-worker execution against a serial reference. Measure cache counters when available, throughput, communication cost, tail latency and scaling efficiency.

### Phase 4 — accelerated engineering service

Add a task queue and development coordinator that dispatches independent build/test/benchmark tasks to qualified workers, collects logs and artifacts, retries failed tasks and publishes consolidated results. Every report records worker identity, cache topology, compiler flags, source commit and checksums.

## Hardware and measurement rules

- Count each unique L3 instance once using cache ID and `shared_cpu_list`; do not multiply a shared cache by visible vCPU count.
- Record actual CPU model and sysfs cache topology for every allocation. A runner label does not guarantee a particular CPU SKU.
- A reported 480 MiB L3 is not necessarily exclusively available to the job. Host contention and VM scheduling affect observed performance.
- Working-set sizes are probes, not reserved cache. Do not describe cache as RAM, shared memory or persistent storage.
- Do not infer a stable four-node cohort from four candidate artifacts. Only a simultaneous live transport test proves that.
- Keep model/checkpoint and shared-file storage separate from volatile CPU cache. Durable state belongs in explicit storage with replication and integrity checks.

## Success criteria

1. Four concurrent workers each report at least 256 MiB unique shared L3; preferred result is four at 480 MiB.
2. Every worker passes MF-DRP and graph runtime self-tests.
3. Every worker produces the same deterministic FP4 graph checksum.
4. Live cohort test proves authenticated bidirectional transfers and exact payload checksums.
5. Four-worker FP4 execution is compared with a serial reference, including communication overhead; no speedup claim without measured end-to-end results.
6. Worker loss/replacement and task retry are demonstrated and documented.

## Existing foundation

This project builds on `experiments/cache_fabric/cache_fabric_bench.cpp`, `experiments/cache_fabric/cache_probe_bench.cpp`, and `.github/workflows/matrixflow-cache-fabric.yml` on `mf-avx2-communication-unit`. The existing topology record documents three 32 MiB L3 workers and one Xeon 6975P-C worker exposing 480 MiB L3 in a four-runner observation. It also explains why cache capacity and synthetic bandwidth must be measured separately.

## Scope and safety

This branch is experimental and does not change `main`. No external Cloudflare exposure is part of Phase 1. Internal networking must use authenticated, documented channels before external exposure. No Tailscale dependency is introduced.

## Round-robin high-cache acquisition (restored from the proven Cache Hunter)

The first fixed four-job live test exposed why the project must not assume that four simultaneous `ubuntu-24.04` allocations are four high-cache machines: the initial allocations included AMD guests reporting only 32 MiB L3. We have therefore restored the previously validated Cache Hunter acquisition pattern instead of treating the first four jobs as the compute cohort.

Workflow: `.github/workflows/matrixflow-high-cache-round-robin-acquire.yml`

- It cycles through up to 100 candidate job slots, with no more than 20 active candidates at once.
- Each candidate reads its actual CPU model and deduplicated guest-visible L3 topology.
- Only the exact Intel Xeon 6975P-C / 480 MiB L3 target is accepted for this four-node 1.875 GiB goal.
- A non-match exits promptly, releasing the hosted runner slot for the next candidate.
- A match publishes a short-lived qualification artifact and remains active while the acquisition controller waits for four matches.
- When four matches are present, the retained candidates run the bounded 256 MiB cache-resident workload and release.
- The coordinator verifies distinct GitHub runner IDs, exact CPU/cache qualification, and overlapping job intervals. Artifact history alone is not treated as simultaneous capacity.
- Acquisition is bounded (15-minute matching window by default) and uses normal GitHub-hosted runner concurrency; it does not bypass quotas or create permanent reservations.

This is a targeted use of the already demonstrated Cache Hunter method. On 2026-12-27, Cache Hunter verified 20 distinct 6975P-C / 480 MiB guest-visible L3 runner VMs active together (9,600 MiB aggregate). That proves the allocation pattern can find this hardware; it does not guarantee a fresh cohort on every run. The new four-worker workflow must still complete its own run before we claim four workers acquired together.

The four-node target is 4 × 480 MiB = 1,920 MiB (1.875 GiB) of separate VM-visible L3 capacity. This is not one shared/coherent cache and does not establish physical-host cache independence. Once acquired, the live networking phase must attach the authenticated MatrixFlow overlay to these selected workers rather than to arbitrary first-come candidates.


## Default deployment model: four primary + four backup

The default target is now an eight-worker high-cache fabric organised as two independently qualified cohorts:

- **Primary pool:** four Intel Xeon 6975P-C workers, each reporting exactly 480 MiB guest-visible L3.
- **Backup pool:** a separate four-worker cohort meeting the same CPU and L3 requirement. Do not count a primary worker twice or reuse primary artifacts as backup evidence.
- **Combined capacity target:** 3,840 MiB (3.75 GiB) of aggregate VM-visible L3 across eight separate cache domains. This is not shared cache and does not prove that the VMs occupy distinct physical hosts.
- **Acquisition method:** round-robin probing, immediate release of non-matches, short-lived qualification artifacts, unique runner-ID checks, and a common-overlap assertion.
- **Communications target:** once both cohorts have been qualified, attach the selected workers to the authenticated MatrixFlow internal network. Test bidirectional payload integrity, peer discovery, routing, reconnect, queueing, controller failover and throughput. Keep external Cloudflare exposure out of this phase.

The primary cohort was verified in run [52709470622](https://github.com/pirateal/MatrixFlow/actions/runs/52709470622): five exact-target reports, five distinct runner IDs, four selected workers, 76 seconds of common overlap, and 1,920 MiB aggregate L3. The fifth candidate is an extra qualified observation, not a substitute for the separately acquired backup cohort.

The backup cohort has its own workflow, run and artifact namespace: `.github/workflows/matrixflow-high-cache-backup-acquire.yml`. Its coordinator must independently pass the same four-worker assertion before it is called a backup pool.

**Runner lifetime limitation:** GitHub-hosted runners are ephemeral. A successful acquisition workflow releases its VMs when its jobs finish; it does not create a permanent server reservation. The eventual eight-worker live-fabric workflow must reacquire and hold the selected primary/backup workers while network and cache workloads run. The 4+4 acquisition records establish the hardware target and repeatability, not continuous availability between runs.
