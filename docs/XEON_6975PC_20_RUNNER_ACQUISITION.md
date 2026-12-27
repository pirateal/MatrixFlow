# MatrixFlow — 20 × Intel Xeon 6975P-C Cache Acquisition

**Date:** 2026-12-27  
**Branch:** `matrixflow-cache-hunter-v1`  
**Result:** 20 exact Intel Xeon 6975P-C runner VMs were simultaneously active, each reporting exactly 480 MiB of unique VM-visible L3 cache.

## Verified result

At **2026-12-27 12:54:25.710 UTC**, GitHub Actions job records showed:

- **20** exact-target candidate jobs in progress.
- **20 distinct GitHub runner IDs** (no duplicates).
- Every A/B job was in its `Retain matching machine for acquisition window` step. Those workflows only enter that step when the exact CPU and exact 480 MiB test passes.
- The Cache Hunter candidate was in its `Retain qualified runner and perform cache-resident work` step after the same exact CPU/L3 test.
- The latest-starting runner had started at **12:50:51 UTC**. All 20 jobs were still active at the observation, proving at least **52.771 seconds** of common active overlap.

### Aggregate cache

| Measure | Verified value |
|---|---:|
| Simultaneously active target runners | 20 |
| Exact CPU model | Intel Xeon 6975P-C |
| Unique VM-visible L3 per runner | 480 MiB |
| Aggregate VM-visible L3 | 9,600 MiB |
| Aggregate VM-visible L3 | **9.375 GiB** |
| Aggregate bytes | 10,066,329,600 |
| Distinct GitHub runner IDs | 20 |
| Common active overlap at audit | At least 52.771 seconds |

This achieves the requested 20-runner acquisition target. It is a sum of 20 local L3 cache domains, not one coherent shared cache.

## Acquisition runs

The verified set was assembled across three simultaneously active workflow runs:

| Batch | Run | Exact matches active at audit | Workflow behaviour |
|---|---|---:|---|
| A | [52110738702](https://github.com/pirateal/MatrixFlow/actions/runs/52110738702) | 7 | 256 Ubuntu 24.04 candidates; strict CPU/L3 match; 45-minute bounded retention |
| B | [52110738581](https://github.com/pirateal/MatrixFlow/actions/runs/52110738581) | 12 | 256 Ubuntu 24.04 candidates; strict CPU/L3 match; 45-minute bounded retention |
| C | [52110844804](https://github.com/pirateal/MatrixFlow/actions/runs/52110844804) | 1 | 100-candidate rolling Cache Hunter; exact match; 256 MiB cache workload while waiting |

**Important:** the 20-machine result is verified across the three runs combined. No claim is made that a single workflow run acquired all 20.

## Runner inventory at the verified snapshot

Every entry below had job status `in_progress`, had no `completed_at` timestamp, and was in the exact-match retention step at the audit time.

| Batch | Candidate | GitHub runner ID | Actions job ID | Job started (UTC) |
|---|---:|---:|---:|---|
| A | 000 | 1000017969 | 161132910824 | 12:47:23 |
| A | 012 | 1000017980 | 161132910901 | 12:47:32 |
| A | 002 | 1000017986 | 161132910940 | 12:47:38 |
| A | 018 | 1000017990 | 161132910969 | 12:47:41 |
| A | 019 | 1000017988 | 161132911005 | 12:47:39 |
| A | 020 | 1000017998 | 161132911008 | 12:49:46 |
| A | 025 | 1000018012 | 161132911038 | 12:50:51 |
| B | 003 | 1000017944 | 161132909866 | 12:47:09 |
| B | 012 | 1000017943 | 161132909904 | 12:47:09 |
| B | 010 | 1000017950 | 161132909993 | 12:47:10 |
| B | 023 | 1000017966 | 161132910007 | 12:47:21 |
| B | 016 | 1000017953 | 161132910035 | 12:47:09 |
| B | 001 | 1000017958 | 161132910074 | 12:47:15 |
| B | 018 | 1000017954 | 161132910120 | 12:47:10 |
| B | 017 | 1000017955 | 161132910171 | 12:47:10 |
| B | 035 | 1000017995 | 161132911725 | 12:47:54 |
| B | 033 | 1000017991 | 161132911733 | 12:47:45 |
| B | 036 | 1000017997 | 161132912068 | 12:48:04 |
| B | 039 | 1000018006 | 161132912105 | 12:50:07 |
| C | 007 | 1000017999 | 161133249938 | 12:49:46 |

The runner IDs are all distinct. Candidate IDs repeat between A and B, but they are different Actions jobs on different runner IDs and therefore count as separate GitHub runner allocations.

## How the exact match is enforced

### Batches A and B

Source: `experiments/xeon_6975p_hunter/acquire.py`.

A candidate is accepted only when both conditions are true:

1. The CPU model is Intel and matches the `6975p-c` model token.
2. The deduplicated unique visible L3 total is exactly `480 × 1024 × 1024` bytes.

The workflow enters the retention step only when `target_match == true`. The seven A jobs and twelve B jobs listed above were all observed in that retention step.

### Cache Hunter batch C

Source: `experiments/cache_hunter_6975/acquire_6975.py`.

C uses the same exact CPU token and exact 480 MiB byte count. The matching candidate publishes a run-scoped qualified artifact and performs a bounded 256 MiB random-access cache workload while holding its runner.

The C workflow is designed to verify 20 matches within its own run. It contributed one runner to the cross-run 20-machine set. Its own coordinator is not the authority for the cross-run aggregate and may report that its local 20-worker target was not met.

## Technical interpretation

- The 480 MiB figures are **guest/VM-visible L3 cache topology** reported by each GitHub-hosted runner. This does not prove that each VM has an exclusive physical cache or that the 20 VMs map to 20 independent physical cache chips.
- The 20 local caches are not directly addressable by other runners. Cross-runner access requires the MatrixFlow communication fabric and incurs network latency.
- The target is a simultaneously active inventory, not a persistent machine pool. GitHub-hosted VMs are ephemeral and are released when their Actions jobs complete.
- This result proves 20 simultaneous qualified runner allocations at the audit time. It does not establish a 64 GiB cache pool; the acquired set totals 9.375 GiB of VM-visible L3.

## Operational note

The A/B workflows were configured with large 256-candidate matrices and 45-minute retention windows; the C run has its own 100-candidate matrix and a 15-minute maximum acquisition wait for each qualified candidate. These workflows do not share a global stop condition. The verified target has been reached, but queued candidates may continue after held jobs release. Avoid treating queued jobs as acquired hardware, and stop unnecessary candidate runs after preserving the desired measurement window.

## Next engineering step

Use the acquired cohort for a bounded MatrixFlow cache-resident workload and inter-runner communication test while the workers are still active. The next benchmark must report per-runner cache working-set latency/bandwidth, TCP/QUIC transfer costs, and end-to-end tile throughput. The benchmark should run inside the existing worker jobs or in a coordinated workflow; it must not assume that a sleeping runner is remotely controllable.

---
**Conclusion:** MatrixFlow has now acquired and independently audited **20 simultaneously active Intel Xeon 6975P-C GitHub runner VMs**, each reporting **480 MiB L3**, for **9.375 GiB aggregate VM-visible L3**.
