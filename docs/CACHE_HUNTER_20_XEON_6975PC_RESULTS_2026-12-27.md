# 20-runner Xeon 6975P-C L3 acquisition results — 2026-12-27

## Acquisition result

**Target achieved: 20 simultaneously active GitHub-hosted runner VMs**, each reporting the exact Intel Xeon 6975P-C CPU model and exactly 480 MiB of guest-visible L3 cache.

At the verified Jobs API snapshot:

- 20 matching candidate jobs were `in_progress`.
- 20 distinct GitHub runner names/IDs were present.
- All 20 had an associated exact-match artifact report.
- Every accepted report was produced only after the probe checked the `6975P-C` model token and exactly 503,316,480 bytes of deduplicated L3.
- Latest candidate job start among the selected 20: `2026-12-27T12:50:51Z`; all 20 were still in progress in the same observation.

### Aggregate cache inventory

| Metric | Verified result |
|---|---:|
| Exact target VMs active together | **20** |
| Guest-visible L3 per VM | **480 MiB** |
| Aggregate guest-visible L3 | **9,600 MiB** |
| Aggregate in GiB | **9.375 GiB** |
| Distinct GitHub runner IDs | **20** |

The arithmetic total is 20 × 480 MiB. It is not one physically contiguous or hardware-coherent cache pool.

## Workflow runs

| Batch | Run | Exact matches active in the verified cohort |
|---|---|---:|
| Cache Hunter target batch A | [Run 52110738702](https://github.com/pirateal/MatrixFlow/actions/runs/52110738702) | 7 |
| Cache Hunter target batch B | [Run 52110738581](https://github.com/pirateal/MatrixFlow/actions/runs/52110738581) | 12 |
| Additional 6975P-C acquisition run | [Run 52110844804](https://github.com/pirateal/MatrixFlow/actions/runs/52110844804) | 1 |
| **Total** |  | **20** |

The A/B acquisition workflows each used a 256-candidate matrix with at most 20 parallel jobs. Exact matches uploaded their report then held that runner for 2,700 seconds (45 minutes); non-matches exited immediately. The additional run contributed candidate 007, whose artifact was separately downloaded and inspected.

## Selected live runner inventory

These are the 20 runner identities observed with an active matching job in the same API snapshot. Candidate IDs are scoped to their workflow batch.

| Batch | Candidate | GitHub runner ID |
|---|---:|---:|
| A | 000 | `1000017969` |
| A | 012 | `1000017980` |
| A | 002 | `1000017986` |
| A | 018 | `1000017990` |
| A | 019 | `1000017988` |
| A | 020 | `1000017998` |
| A | 025 | `1000018012` |
| B | 003 | `1000017944` |
| B | 012 | `1000017943` |
| B | 010 | `1000017950` |
| B | 023 | `1000017966` |
| B | 016 | `1000017953` |
| B | 001 | `1000017958` |
| B | 018 | `1000017954` |
| B | 017 | `1000017955` |
| B | 035 | `1000017995` |
| B | 033 | `1000017991` |
| B | 036 | `1000017997` |
| B | 039 | `1000018006` |
| C | 007 | `1000017999` |

## Report-level validation

A downloaded candidate report was inspected directly. It recorded:

- CPU model: `Intel(R) Xeon(R) 6975P-C`
- 4 visible logical CPUs
- L3 group: unified, cache ID 0, shared by CPUs 0–3
- Sysfs L3 size: `491520K`
- Deduplicated L3 bytes: `503316480`
- Both target checks: `model_match=true`, `l3_match=true`

The additional batch C report independently recorded the same CPU model and 480 MiB L3, with its acquisition qualification flags both true. The A/B hit artifacts are created only when the same exact model-and-size predicate passes.

## Retention window and operational status

- The 19 A/B matches use a 45-minute bounded hold.
- The additional batch C match uses a 15-minute bounded acquisition hold.
- These are ephemeral GitHub-hosted VMs. The runner assignment ends when the Actions job exits or times out.
- The machines are not permanently reserved, and the cache inventory is not available after the jobs release.

The 20-runner cohort was verified as active simultaneously. The shorter batch C hold means that this exact 20-machine overlap is temporary; the A/B workers have longer holds. Do not claim a persistent 20-machine pool from this run.

## Technical caveats

1. The 480 MiB figures are **guest-visible L3 topology reported by Linux sysfs**. Distinct GitHub runner IDs establish distinct hosted runner VMs, but do not prove that all 20 VMs occupy separate physical hosts or own 20 physically independent L3 cache slices.
2. The aggregate 9.375 GiB is an inventory sum. Remote cache access is not local L3 access; MatrixFlow would need to move data between workers over the network.
3. The acquisition test proves CPU model, reported L3 size, unique runner identity, and simultaneous job activity. It does not yet prove cache bandwidth, latency, workload scaling, or MatrixFlow throughput across 20 workers.
4. The next benchmark should run a cache-resident working-set test on each selected VM, then compare local compute with network-distributed MatrixFlow tiles.

## Implementation links

- [Targeted acquisition code](https://github.com/pirateal/MatrixFlow/blob/matrixflow-cache-hunter-v1/experiments/xeon_6975p_hunter/acquire.py)
- [Batch A workflow](https://github.com/pirateal/MatrixFlow/blob/matrixflow-cache-hunter-v1/.github/workflows/matrixflow-6975pc-acquire-a.yml)
- [Batch B workflow](https://github.com/pirateal/MatrixFlow/blob/matrixflow-cache-hunter-v1/.github/workflows/matrixflow-6975pc-acquire-b.yml)
- [Additional 100-candidate workflow](https://github.com/pirateal/MatrixFlow/blob/matrixflow-cache-hunter-v1/.github/workflows/matrixflow-cache-hunter-6975-acquire.yml)

GitHub documents a maximum of 256 jobs per matrix per workflow run and plan-dependent standard hosted-runner concurrency:
- https://docs.github.com/en/actions/reference/limits
- https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax

---
Verified from GitHub Actions job records and candidate artifacts on 2026-12-27.
