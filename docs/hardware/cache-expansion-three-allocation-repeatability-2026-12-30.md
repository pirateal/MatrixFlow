# Three-allocation repeatability study — 2026-12-30

**Workflow:** [run 52753542264](https://github.com/pirateal/MatrixFlow/actions/runs/52753542264)  
**Commit tested:** `3f10d3c040ed8eb0a17435953b9700dba4e857de`  
**Branch:** `matrixflow-cache-expansion-fp4-fabric-v2`  
**Result:** all six jobs passed: three independent x86-64 allocations and three independent ARM64 allocations. Each allocation ran 30 tile/working-set combinations with seven randomized repetitions per strategy and uploaded its own inventory, measurements and policy output.

## Cross-allocation results

The following are medians across the three independent allocations. Each allocation first selected its best tile from the six-tile sweep for that working-set size; the median is therefore a median of per-allocation best observed results, not the result of a single fixed tile.

| Architecture | 16 MiB best-tile median | Allocation range | 64 MiB best-tile median | Allocation range |
|---|---:|---:|---:|---:|
| x86-64 | **1.822×** | 1.706–1.943× | **1.793×** | 1.699–1.984× |
| ARM64 | **1.107×** | 1.087–1.112× | **1.107×** | 1.081–1.127× |

The fused path remains faster in all six allocations at both larger working-set sizes. This is stronger evidence than a single-run result, although three allocations are still a small sample.

## Topology-guided L2/4 candidate

The L2/4 selector chose a single candidate tile per allocation, then reported its measured performance across all working-set sizes.

| Architecture | Selected tile | 16 MiB median speedup | 64 MiB median speedup |
|---|---:|---:|---:|
| x86-64 | 256 KiB on two allocations; 64 KiB on one | 1.703× | 1.779× |
| ARM64 | 256 KiB on all three | 1.087× | 1.092× |

The selected-tile results are consistently positive in this sample. The x86 allocations exposed either 512 KiB or 1 MiB L2 per visible instance, so the selector chose 64 KiB or 256 KiB respectively. ARM exposed 1 MiB per visible L2 instance and selected 256 KiB.

The policy is promising as a first-pass candidate generator, but the full sweep often found a different best tile. Keep the selector as a heuristic and continue to measure.

## What is established

- Functional correctness is unchanged: all 16 LUT truth tables, the LUT-composed FP4 adder, and all flat/blocked/fused outputs passed on all six allocations.
- The fused three-stage pipeline shows a repeatable benefit at 16 and 64 MiB in this sample.
- Cache topology can narrow the tile search but does not uniquely determine the optimum.
- ARM gains are smaller than x86 gains, but they were positive in all six large-working-set allocation/size combinations.

## What is not established

- This does not prove physical cache expansion or a general-purpose speedup for arbitrary MatrixFlow workloads.
- The best-tile median is not a fixed-policy result; the chosen tile differs across sizes and allocations.
- The sample is only three allocations per architecture, on one day and one hosted runner family per architecture.
- The measured benefit is consistent with eliminating two intermediate-array writes and reads; the experiment does not isolate cache residency as the only cause.

## Evidence

- [Six-job workflow run](https://github.com/pirateal/MatrixFlow/actions/runs/52753542264)
- x86-64 allocation 1: [artifact 18242042664](https://github.com/pirateal/MatrixFlow/actions/runs/52753542264/artifacts/18242042664)
- x86-64 allocation 2: [artifact 18242151518](https://github.com/pirateal/MatrixFlow/actions/runs/52753542264/artifacts/18242151518)
- x86-64 allocation 3: [artifact 18242446095](https://github.com/pirateal/MatrixFlow/actions/runs/52753542264/artifacts/18242446095)
- ARM64 allocation 1: [artifact 18242855489](https://github.com/pirateal/MatrixFlow/actions/runs/52753542264/artifacts/18242855489)
- ARM64 allocation 2: [artifact 18241068759](https://github.com/pirateal/MatrixFlow/actions/runs/52753542264/artifacts/18241068759)
- ARM64 allocation 3: [artifact 18242107540](https://github.com/pirateal/MatrixFlow/actions/runs/52753542264/artifacts/18242107540)
