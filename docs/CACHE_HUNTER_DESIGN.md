# MatrixFlow Cache Hunter — Design and Experiment Record

**Branch:** `matrixflow-cache-hunter-v1`  
**Status:** v1 pilot implemented and executed successfully. The follow-on acquisition has now verified 20 simultaneously active Intel Xeon 6975P-C runners, each reporting exactly 480 MiB of VM-visible L3, for 9.375 GiB aggregate. See [XEON_6975PC_20_RUNNER_ACQUISITION.md](XEON_6975PC_20_RUNNER_ACQUISITION.md) and [CACHE_HUNTER_PILOT_RESULTS.md](CACHE_HUNTER_PILOT_RESULTS.md).  
**Objective:** determine the maximum legitimate number of simultaneously active GitHub-hosted workers and their unique VM-visible L3 cache capacity, then qualify and retain the best available candidates for bounded experiments.

## Current engineering handoff

- [20-runner Xeon 6975P-C verified acquisition](CACHE_HUNTER_20_XEON_6975PC_RESULTS_2026-12-27.md)
- [Repeatable acquisition runbook](CACHE_HUNTER_REPRODUCTION_RUNBOOK.md)
- [20-node MatrixFlow fast-cache compute test plan](MATRIXFLOW_20_XEON_CACHE_COMPUTE_TEST_PLAN.md)
- [Acquisition implementation](../experiments/xeon_6975p_hunter/acquire.py)
- [Native cache/FP4 benchmark](../experiments/xeon6975pc_bench/cache_fp4_bench.cpp)
- [20-node benchmark workflow](../.github/workflows/matrixflow-6975pc-cache-bench.yml)
- [Research and engineering project register](MATRIXFLOW_RESEARCH_PROJECT_REGISTER.md)
- [Cache-resident virtual circuit fabric architecture](MATRIXFLOW_CACHE_CIRCUIT_FABRIC.md)
- [ICRB native implementation](../experiments/circuit_replication/matrix_circuit_replication.cpp)
- [Circuit replication validation workflow](../.github/workflows/matrixflow-circuit-replication.yml)

The 20-runner acquisition is a completed historical achievement; GitHub-hosted VMs are temporary and must be reacquired before a new multi-node test. The native benchmark workflow and compile/correctness self-test have been added, but do not claim benchmark CI or 20-node performance validation until the corresponding Actions runs complete successfully.

## 1. Target and terminology

The long-range research target is **64 GiB of aggregate, simultaneously resident L3 cache capacity** across independent worker VMs. This is not a unified or coherent cache and is not equivalent to 64 GiB of RAM. A worker's cache remains local; another worker can access its data only through an explicit communication path.

We report these quantities separately:

- **Observed L3:** unique L3 cache groups visible inside one runner VM.
- **Active aggregate L3:** sum of observed L3 across workers verified to be running during the same measurement window.
- **Qualified active L3:** active aggregate from workers meeting a configurable cache and health threshold.
- **Historical inventory:** machines observed in different runs; never add this to active aggregate.
- **Useful resident working set:** data actually retained in cache under a measured workload. This requires separate cache-residency and bandwidth tests.

Guest-visible cache topology is not proof of dedicated physical cache or physical-host isolation. Avoid claims of physical cache ownership.

## 2. Existing evidence

### 16-worker experiment

The previous 16-worker experiment recorded four logical CPUs and roughly 15.3–15.6 GiB RAM per VM. The reported sum of VM-visible L3 was 1,245,708,288 bytes (1,188 MiB). Most workers exposed 32 MiB; two Intel workers exposed 260 MiB and 480 MiB. This is useful historical inventory, but it does not prove that the cache is a coherent pool or that the host-level cache domains are independent.

### 19-worker experiment: synchronization defect found

Run: https://github.com/pirateal/MatrixFlow/actions/runs/52107067391

The workflow configured 19 matrix workers and a coordinator. The coordinator slept for a fixed 60 seconds, downloaded whatever artifacts existed at that instant, and aggregated **only two worker reports**:

- workers measured by coordinator: 2 of 19
- aggregate visible L3 in that incomplete snapshot: 67,108,864 bytes (64 MiB)
- both reports were AMD EPYC 9V74 with 32 MiB visible L3 each
- the coordinator correctly marked all-workers-present as false

The other worker jobs uploaded reports later. This proves the fixed-delay coordinator is not a valid synchronization mechanism when candidate jobs are queued or start at different times. The workflow's eventual job completion must not be mistaken for 19 simultaneously active workers.

**Correction:** never use a fixed sleep as proof that all workers have been acquired. A coordinator must verify the expected report set and the actual worker-active window. A worker report uploaded after its worker has exited is historical inventory, not active capacity.

### Recovered predecessor: rotating cache candidates

The earlier `runner-platform` branch contains the acquisition pattern the user was recalling:

- `.github/workflows/matrixflow-cache-fabric.yml` requests a 12-candidate matrix, alternating `ubuntu-22.04` and `ubuntu-24.04`, with `max-parallel: 12`.
- Each candidate interrogates CPU/cache topology and runs a bounded cache benchmark.
- The workflow records the candidate's visible L3 and benchmark status.
- The selection job ranks candidates and selects the best four distinct workers.
- It uses a 256 MiB visible-L3 threshold as a high-cache target, but still selects the best four for functional distributed-compute validation when fewer than four meet that threshold.
- `.github/workflows/matrixflow-cache-cohort.yml` separately defines a four-worker high-cache cohort and keeps a candidate doing L3-sized work only when its visible L3 is at least 256 MiB. Its comments explicitly refer to retrying additional cohorts.

This is the same **acquire → inspect → rank → retain the best → retry another cohort** strategy, not a new idea. It is the predecessor to Cache Hunter and should be reused. I have not yet found evidence proving that this specific workflow acquired 70 distinct workers in one run or 70 simultaneously; that exact count still needs to be recovered from older run records or artifacts.

The predecessor also exposes a design limitation we should improve: its candidate benchmark and top-four selection are useful, but a completed workflow artifact alone does not prove that selected workers were all active together at the coordinator's measurement point. Cache Hunter adds explicit overlap accounting.

## 3. Cache Hunter acquisition protocol

### Phase A — establish the real concurrency ceiling

1. Run a small, explicitly bounded batch (start with two candidates).
2. Record job start/end times, queue delays, runner labels, and actual overlap.
3. Repeat at progressively larger batches only while permitted concurrency and quota allow.
4. Calculate the maximum observed simultaneous workers from overlapping job intervals, not from matrix size or configured `max-parallel`.
5. Stop increasing batch size when queueing, rate limits, quota, or policy constraints make the experiment inefficient.

The 21-candidate test demonstrated why matrix size is not concurrency: while four existing MatrixFlow RPC jobs were active, Cache Hunter reached a peak of 16 candidates and the remaining five ran in a later wave. A later isolated 21-candidate test reached 20 simultaneously active candidate jobs, with the 21st queued until a slot opened. The observed effective concurrency boundary is 20 standard GitHub-hosted jobs in this workload; the connected repository does not expose the account's billing tier. The subsequent exact-model acquisition successfully filled those 20 concurrent slots with 20 distinct Intel Xeon 6975P-C / 480 MiB L3 runners across three workflows.

### Phase B — candidate inventory and qualification

Each candidate reports:

- CPU model, architecture, logical CPUs, and visible core topology
- L1/L2/L3 cache sizes and sharing masks
- unique L3 cache groups, deduplicated by cache identity and `shared_cpu_list`
- RAM total/available
- bounded CPU and cache microbenchmarks
- runner/job identity and UTC timestamps
- probe status and any missing topology fields

Default qualification should be configurable, not hard-coded. Initial experiment suggestion: `MIN_L3_MIB=256`, then compare with a no-threshold baseline. This threshold is a discovery setting, not a claim that such runners are common.

A candidate that fails qualification should upload its small rejection record and exit promptly. A qualifying candidate may remain active only for a bounded, explicitly configured measurement window. No indefinite sleeps, persistent hidden workloads, or attempts to evade GitHub concurrency or usage limits.

### Phase C — coordinator and active-set accounting

The coordinator must:

1. Know the expected candidate IDs for the current batch.
2. Poll for the complete set of candidate records with a bounded timeout.
3. Verify worker job states and time intervals through the Actions job API.
4. Compute the intersection of the candidate measurement windows.
5. Count only qualifying workers active in that common interval.
6. Publish separate counts for discovered, rejected, qualified, active, and queued candidates.
7. Fail the active-set assertion if it cannot prove overlap.

Artifact presence alone is insufficient: an artifact persists after the worker exits. The coordinator must correlate each report with its job's start/completion timestamps.

### Phase D — selection and replacement

Within the permitted active set, rank candidates by:

1. unique visible L3 bytes
2. measured cache-resident random-access latency and bandwidth
3. CPU throughput under a consistent bounded workload
4. useful core count and architecture
5. RAM headroom and network quality

Do not rank solely on cache size. A large reported L3 with poor access performance may be less useful than a smaller, faster cache. Retain rejected records as historical inventory, but release rejected jobs promptly.

## 4. Important technical correction: cache topology

The current `cache_fabric.py` reads cache indexes under `cpu0` only and sums visible L3 index entries. The Hunter probe must enumerate all visible CPU cache indexes and deduplicate shared cache groups. This avoids undercounting multi-group layouts and double-counting one shared cache exposed through several CPU directories.

The report must preserve the raw topology (cache ID, level, type, size, shared CPU list) alongside the deduplicated total. If the guest does not expose enough information to identify unique groups, mark the topology as uncertain rather than guessing.

## 5. Feasibility arithmetic

The 64-GiB target is demanding. Using observed per-worker values only as rough planning cases:

| Visible L3 per worker | Approximate workers for 64 GiB |
|---:|---:|
| 480 MiB | 137 |
| 260 MiB | 253 |
| 32 MiB | 2,048 |

These are arithmetic estimates, not predictions of runner availability. The actual result depends on concurrency limits, machine allocation distribution, cache topology, and whether the reported cache groups are genuinely distinct across VMs.

## 6. Workload validation

Once an active set is established, test more than capacity:

- cache-size sweep with sequential and dependent-random access
- working sets below, near, and above each worker's L3
- local cache bandwidth and latency
- network transfer latency/bandwidth between workers
- distributed MatrixFlow tile placement and data movement
- end-to-end throughput against a single-worker baseline and the local RTX 3060

A sum of local caches does not imply remote L3 access. Distributed execution will incur network costs. For LLM/MoE workloads, prioritize expert and tile locality, measure transfer overhead, and compare tokens/s rather than inferring speed from cache size.

## 7. Cache Hunter v1 pilot implementation

Committed on branch `matrixflow-cache-hunter-v1`:

- `experiments/cache_hunter/cache_hunter_probe.py`
  - Enumerates L3 cache indexes beneath every visible CPU directory.
  - Deduplicates repeated cache groups using level, type, cache ID, shared CPU list, and size.
  - Preserves the representative raw topology entry and computes the visible unique L3 sum.
  - Records runner identity, architecture, CPU model, UTC probe interval, and qualification result.
  - Runs a bounded five-second random-access touch probe and a finite candidate hold window (capped at 120 seconds).
- `.github/workflows/matrixflow-cache-hunter.yml`
  - Current workflow uses 21 candidate slots and `max-parallel: 21`.
  - Defaults to a 256 MiB visible-L3 qualification threshold and 45-second candidate window.
  - Uploads one JSON report per candidate.
  - Coordinator requires the complete 21-report set, queries GitHub Actions job intervals, and calculates peak simultaneous candidate jobs using an interval sweep.
  - Separates candidate-job concurrency from the historical number of candidate reports. A full report set does not imply one common active window.

**Implementation commit references:**

- Probe: `2c6fdb047353786e7dd21acd7c9a53c7f7236723`
- Two-candidate workflow: `294b685195eafe5b2279311d54bf8cc7bbfe00bf`
- Coordinator API URL correction: `7de28931cf39a9caacc55a7096f031763e9858ae`
- Twelve-candidate concurrency accounting: `ff6ae008945a4335da7742107e6172b12e8d7378`
- Twenty-one-candidate boundary test: `ba97c325c31c1c033884d117bf5f5918505dd441`

### Verified execution results

1. **Two-candidate corrected pilot — [run 52108969945](https://github.com/pirateal/MatrixFlow/actions/runs/52108969945):** passed. Two candidate jobs overlapped for 49 seconds. An Intel Xeon Platinum 8573C exposed 260 MiB and qualified; an AMD EPYC 7763 exposed 32 MiB.
2. **Twelve-candidate cohort — [run 52109199368](https://github.com/pirateal/MatrixFlow/actions/runs/52109199368):** passed. All 12 candidates overlapped for 49 seconds. The cohort exposed 1,768 MiB visible L3 in total, including 1,480 MiB across four candidates at or above 256 MiB.
3. **Twenty-one-candidate boundary test — [run 52109535302](https://github.com/pirateal/MatrixFlow/actions/runs/52109535302):** passed with 21/21 reports. Candidate-job peak was 16, not 21; the 21 candidates were allocated in two waves. The first wave contained 16 simultaneous candidates, with 1,864 MiB visible L3 and 1,480 MiB qualified. Five later candidates contributed another 1,292 MiB of historical inventory, not simultaneous cache.

During the first wave of the 21-candidate test, four pre-existing MatrixFlow llama.cpp RPC worker jobs were also active. The account therefore had 20 observed concurrent GitHub Actions jobs across those two workflows. This is consistent with GitHub's documented 20-job standard-runner limit for Free accounts, but the account's plan tier is not visible through the repository connection. Official current limits: [GitHub Actions limits](https://docs.github.com/en/actions/reference/limits).

Across all 21 candidate reports, the historical inventory was 3,156 MiB visible L3, including 2,740 MiB on eight candidates meeting the 256 MiB threshold. Do not describe those batch-wide totals as simultaneously acquired capacity.

See [CACHE_HUNTER_PILOT_RESULTS.md](CACHE_HUNTER_PILOT_RESULTS.md) for the complete tables, wave separation, run links, caveats, and next experiment.

### Next execution steps

1. Let the existing four-worker RPC workflow finish; do not cancel it to manufacture a cleaner result.
2. Run the 21-candidate Cache Hunter cohort again with no competing workflow, to determine whether this account can run 20 candidates simultaneously when the four RPC slots are free.
3. If 20 is confirmed and the account tier permits more, test the next bounded step (for example 32 or 40) and keep measuring actual job overlap, queue delay, and qualified L3.
4. Do not launch a 70-job cohort until the plan's permitted concurrency and a need for that scale are established.

## 9. Exact 20-runner 6975P-C acquisition — achieved

At **2026-12-27 12:51:43.771 UTC**, a live audit across three concurrent workflows found **20 active exact-target runners**, all with distinct GitHub runner IDs:

- Batch A: 7 matches — [run 52110738702](https://github.com/pirateal/MatrixFlow/actions/runs/52110738702)
- Batch B: 12 matches — [run 52110738581](https://github.com/pirateal/MatrixFlow/actions/runs/52110738581)
- Cache Hunter batch C: 1 match — [run 52110844804](https://github.com/pirateal/MatrixFlow/actions/runs/52110844804)

All A/B jobs were in their exact-match retention step, whose condition is only true when the CPU is Intel Xeon 6975P-C and deduplicated visible L3 is exactly 480 MiB. C's qualifier uses the same strict model and byte-count check. All 20 jobs were active in the same GitHub API snapshot, with no completed timestamps and no duplicate runner IDs.

**Measured result:** 20 × 480 MiB = **9,600 MiB = 9.375 GiB = 10,066,329,600 bytes**. The latest of the 20 jobs began at 12:50:51 UTC; the audit at 12:51:43.771 UTC therefore proves at least **52.771 seconds** of common active overlap.

This is a combined set across three workflow runs; do not attribute all 20 to any one workflow. The full runner/job inventory is documented in [XEON_6975PC_20_RUNNER_ACQUISITION.md](XEON_6975PC_20_RUNNER_ACQUISITION.md).

The machines are ephemeral GitHub-hosted VMs and their reported L3 is VM-visible. The result does not prove exclusive physical cache ownership, physical-host independence, a coherent shared cache, or persistent availability after the Actions jobs end. It does prove the requested simultaneous 20-runner VM-visible cache inventory.

**Operational caution:** the A/B matrices each contain 256 candidates and the C matrix contains 100. Their current runs do not share one global stop condition. A future acquisition workflow should coordinate across candidate runs and stop further recruitment immediately when the aggregate target is reached.

## 8. Safety, quota, and operational boundaries

Use only normal GitHub Actions scheduling and the concurrency/usage limits available to the repository and account. Do not attempt to bypass plan limits, create persistent unauthorized runners, or keep jobs alive beyond the stated experiment window. Each workflow must have a finite timeout and a clear cleanup path.

---
**Current conclusion:** MatrixFlow has verified 20 simultaneously active, distinct GitHub runner VMs reporting Intel Xeon 6975P-C and exactly 480 MiB of VM-visible L3 each. The measured aggregate is **9.375 GiB**, with at least **52.771 seconds** of common active overlap at the audit snapshot. This achieves the 20-machine acquisition target. Physical cache independence, sustained MatrixFlow performance, and the larger 64 GiB target remain unproven.


## 10. Target-host MatrixFlow circuit benchmark integration

The existing [6975P-C cache/FP4 benchmark workflow](../.github/workflows/matrixflow-6975pc-cache-bench.yml) now also runs MatrixFlow's complete virtual circuit family on each exact-target hit. The probe requires the exact Intel Xeon 6975P-C model token and exactly 480 MiB of deduplicated VM-visible L3 before any circuit benchmark is run.

On each accepted worker the workflow compiles and self-tests:

- [ICRB isolated 4-bit ALU population](../experiments/circuit_replication/matrix_circuit_replication.cpp)
- [Stateful ALU/register-bank/ALU pipeline](../experiments/circuit_replication/matrix_pipeline_benchmark.cpp)
- [Recurrent two-ALU feedback circuit](../experiments/circuit_replication/matrix_feedback_benchmark.cpp)

It then runs quick or full working-set sweeps; the default full profile covers 16, 64, 128, 256, 384, 448, 480 and 512 MiB. A report packager validates each JSON schema and exactness flag and attaches the per-host CPU model, visible cache groups, RAM, compiler and runner metadata.

**First target-host run:** [52125607105](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105) was launched by the workflow integration commit. Four exact CPU/L3 matches have been identified so far: candidates 004, 006, 009 and 018. Candidate 004 reported Intel Xeon 6975P-C, four visible CPUs and one unified 480 MiB L3 group shared across CPUs 0–3. All three circuit executables compiled and passed their target-host correctness tests. The 35-minute job timeout then cancelled candidate 004 during its recurrent-feedback benchmark. Its preceding ALU sweep completed at 8.38–10.27 billion bit-sliced evaluations/s over 16–512 MiB working sets (82.9–101.6× the scalar reference); its stateful pipeline completed at 1.64–2.23 billion evaluations/s (138.8–188.6× the scalar reference). Every reported result had exact scalar agreement. These are raw job-log measurements only: the feedback sweep, report packaging and artifact upload did not complete. Candidates 006, 009 and 018 were still active in their full sweeps at the last audit. The cohort has 256 candidates configured for up to 20 parallel workers; at that audit 18 jobs were completed non-matches, one exact-match job was cancelled, three exact-match jobs were active and 234 jobs were queued. Do not treat this as a completed 20-worker cohort. Working-set allocation is not proof of L3 residency or physical cache exclusivity.

**Acceptance for this phase:** collect per-host reports; verify exact CPU/L3 identity and distinct runner IDs; compare isolated ALU, stateful pipeline and recurrent feedback curves against the existing cache/FP4 measurements; identify the per-host throughput and latency knee. Use hardware cache counters only where the hosted guest exposes them; record unavailable counters rather than inferring them.

### Cache/FP4 harness measurement correction

Review of the first candidate 004 cache report exposed a compiler-optimisation flaw in cache_fp4_bench.cpp v1: read, read/modify/write, random-gather and Z16/GF(2) timed loops did not expose their accumulated results, permitting -O3 to eliminate or transform the work. Those v1 rates are invalid and are explicitly excluded from analysis. The source now uses compiler barriers and checksums, emits schema matrixflow.6975pc.cache-bench.v2, and the self-test enforces realistic metric bounds. Corrected harness CI is [run 52126342531](https://github.com/pirateal/MatrixFlow/actions/runs/52126342531) (**passed**, schema v2 self-test artifact uploaded). The current cohort run [52125607105](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105) uses its earlier v1 checkout, so only its exact hardware probe and independent circuit outputs should be used; do not use its cache/FP4 throughput fields.

