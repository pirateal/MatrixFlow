# MatrixFlow Cache Hunter — Design and Experiment Record

**Branch:** `matrixflow-cache-hunter-v1`  
**Status:** v1 pilot implementation committed; first execution still requires a verified workflow dispatch/run. The implementation is not yet a successful hardware-acquisition result.  
**Objective:** determine the maximum legitimate number of simultaneously active GitHub-hosted workers and their unique VM-visible L3 cache capacity, then qualify and retain the best available candidates for bounded experiments.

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

The 19-job test indicates that configured matrix size is not sufficient evidence of concurrency. We must establish the actual ceiling before planning a 70-worker or 64-GiB target.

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
  - Starts two candidates with `max-parallel: 2`.
  - Defaults to a 256 MiB L3 qualification threshold and 45-second candidate window.
  - Uploads one report per candidate.
  - Coordinator requires both reports and queries the Actions jobs API to calculate the intersection of actual job start/completion intervals.
  - Fails the simultaneous-candidate assertion if the overlap is not positive.

**Commit references:**

- Probe: `2c6fdb047353786e7dd21acd7c9a53c7f7236723`
- Workflow: `294b685195eafe5b2279311d54bf8cc7bbfe00bf`

**Execution status:** the workflow file is present and enabled in the repository's Actions workflow listing, but the branch pushes observed during implementation launched the pre-existing `matrixflow-github-native-four-runner.yml` workflow instead. No successful Cache Hunter candidate run has yet been verified. Do not treat implementation or workflow registration as acquired hardware.

### Next execution steps

1. Confirm the Cache Hunter workflow is available to run from the intended branch in the GitHub Actions UI, or make it available on the default branch through the normal review/merge process if GitHub requires that for manual dispatch.
2. Run the default two-candidate pilot and inspect both candidate artifacts and coordinator logs.
3. Verify positive overlap from the Actions job API, not just the candidate report timestamps.
4. Inspect whether the two guest-visible cache inventories differ and whether either candidate meets 256 MiB.
5. Only after a clean pilot, increase concurrency in small steps and record queue delay, overlap, and qualified L3 separately.

## 8. Safety, quota, and operational boundaries

Use only normal GitHub Actions scheduling and the concurrency/usage limits available to the repository and account. Do not attempt to bypass plan limits, create persistent unauthorized runners, or keep jobs alive beyond the stated experiment window. Each workflow must have a finite timeout and a clear cleanup path.

---
**Current conclusion:** the earlier cache measurements justify building a better acquisition and qualification system. They do not yet establish that 64 GiB, or even 70 simultaneous workers, is available. The next experiment must measure actual concurrency before scaling.
