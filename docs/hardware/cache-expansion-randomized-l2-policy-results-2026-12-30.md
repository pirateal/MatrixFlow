# Randomized cache benchmark and L2-guided tile selection — 2026-12-30

**Workflow:** [run 52753326180](https://github.com/pirateal/MatrixFlow/actions/runs/52753326180)  
**Commit:** `30c81ecaa551c6db181d47aeb46756c56211bada`  
**Branch:** `matrixflow-cache-expansion-fp4-fabric-v2`  
**Result:** x86-64 and ARM64 passed; 30 tile configurations per architecture; seven randomized repetitions per configuration; topology policy completed and evidence artifacts uploaded.

## Method improvements

- Warm each of the flat, blocked and fused strategies.
- Randomize strategy order independently in each of seven rounds.
- Report median of seven elapsed-time samples.
- Preserve the full six-tile sweep as the control.
- Read the guest-visible L2 instance size from sysfs and nominate the nearest swept tile to L2/4. The policy reports an observed candidate; it does not replace or hide the sweep.

This reduces fixed execution-order bias but does not eliminate cloud VM contention, CPU frequency changes, or host-level placement differences.

## Runner fingerprints

| Property | x86-64 | ARM64 |
|---|---|---|
| CPU | AMD EPYC 7763 64-Core | Arm Neoverse-N2 |
| Visible CPUs | 4 | 4 |
| L1 data | 64 KiB (2 instances) | 256 KiB (4 instances) |
| L2 total reported by lscpu | 1 MiB (2 instances) | 4 MiB (4 instances) |
| L2 instance read from sysfs | 512 KiB | 1 MiB |
| Shared L3 | 32 MiB | 128 MiB |

The policy uses the sysfs instance size: 512 KiB on x86-64 and 1 MiB on ARM64. Its L2/4 targets are therefore 128 KiB and 256 KiB respectively. Because the sweep samples discrete tile sizes, x86 selected 64 KiB as the nearest swept candidate; ARM selected 256 KiB exactly.

## Best fused result from the full sweep

| Working set per input array | x86-64 best tile | x86-64 speedup | ARM64 best tile | ARM64 speedup |
|---:|---:|---:|---:|---:|
| 256 KiB | 256 KiB | 1.485× | 4 KiB | 1.011× |
| 1 MiB | 256 KiB | 1.463× | 4 KiB | 1.004× |
| 4 MiB | 16 KiB | 1.401× | 4 MiB | 1.030× |
| 16 MiB | 1 MiB | 1.932× | 1 MiB | 1.030× |
| 64 MiB | 256 KiB | 1.927× | 1 MiB | 1.033× |

The best tile is selected separately per working-set size, so this table is an upper-envelope result from the sweep, not one fixed policy.

## L2/4 candidate results

The topology selector nominates 64 KiB on x86-64 and 256 KiB on ARM64 for all tested working-set sizes.

| Working set | x86 selected-tile speedup | ARM selected-tile speedup |
|---:|---:|---:|
| 256 KiB | 1.446× | 0.972× |
| 1 MiB | 1.436× | 0.969× |
| 4 MiB | 1.344× | 1.018× |
| 16 MiB | 1.931× | 1.024× |
| 64 MiB | 1.879× | 1.025× |

This simple topology heuristic tracks a useful x86 tile for the larger workloads, but it is not a universal selector: on ARM the L2/4 tile is nearly neutral, while smaller or larger tiles sometimes measure slightly better. The full sweep remains necessary.

## Interpretation

1. **Fusion remains the major improvement on x86.** The randomized seven-round measurements still show roughly 1.9× at 16 and 64 MiB.
2. **ARM gains are small.** The best observed result is about 3.3% at 64 MiB. That is small enough to be sensitive to VM noise and should not be treated as a stable performance claim yet.
3. **Cache topology helps narrow candidates, not determine an optimum.** The L2/4 heuristic selected a useful x86 tile, but it did not identify the best tile at every working-set size and was not especially useful on ARM.
4. **The speedup is not physical cache expansion.** The strongest explanation remains avoiding two full intermediate-array writes and reads in the fused pipeline.
5. **One fresh allocation per architecture is still insufficient for repeatability.** Next, repeat the benchmark on multiple fresh allocations and report medians and spread across allocations.

## Evidence

- [Workflow run](https://github.com/pirateal/MatrixFlow/actions/runs/52753326180)
- [x86-64 artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52753326180/artifacts/18242102383)
- [ARM64 artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52753326180/artifacts/18242730682)
