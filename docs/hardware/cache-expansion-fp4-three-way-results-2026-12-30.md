# FP4 cache expansion v2 — three-way pipeline results

**Workflow:** [run 52752011135](https://github.com/pirateal/MatrixFlow/actions/runs/52752011135)  
**Branch:** `matrixflow-cache-expansion-fp4-fabric-v2`  
**Commit tested:** `c832fb3b32fc5687d4891a96d1f9586724774db1`  
**Result:** x86-64 and ARM64 jobs passed. All 16 truth tables passed exhaustive scalar-versus-packed checks; all 30 working-set/tile pairs per architecture matched byte-for-byte across flat, blocked and fused implementations.

## Three execution strategies

- **Flat:** three full-array passes, writing two intermediate arrays.
- **Blocked:** processes one tile at a time but still writes and rereads both intermediate arrays within each tile.
- **Fused:** processes the tile in one loop, keeps both intermediate values local, and writes only the final output.

This control is important: it separates cache-blocking effects from the savings due to eliminating intermediate-array traffic.

## Actual runner fingerprints

| Property | x86-64 | ARM64 |
|---|---|---|
| CPU | AMD EPYC 9V74 80-Core Processor | Arm Neoverse-N2 |
| Visible CPUs | 4 | 4 |
| L1 data | 64 KiB per core | 64 KiB per core |
| L2 | 2 MiB per core | 1 MiB per core |
| Shared L3 | 32 MiB | 128 MiB |

The x86 runner differs from the first v2 run, which was an Intel Xeon 6975P-C with 480 MiB shared L3. The runner label alone therefore cannot identify cache topology.

## Best observed results by per-array working-set size

The table reports the best measured tile among six tested sizes. The selection is exploratory and should not be treated as a production tuning policy.

| Per-array size | x86 best fused speedup | x86 best blocked speedup | ARM best fused speedup | ARM best blocked speedup |
|---:|---:|---:|---:|---:|
| 256 KiB | 1.102× | 1.133× | 1.230× | 1.229× |
| 1 MiB | 1.334× | 1.424× | 1.024× | 1.001× |
| 4 MiB | 1.870× | 1.337× | 1.049× | 0.994× |
| 16 MiB | 2.132× | 1.387× | 1.102× | 1.038× |
| 64 MiB | 1.746× | 1.257× | 1.058× | 0.985× |

## What this tells us

1. **Fusion is the stronger lever on x86.** At 16 MiB per array, the best fused path was 2.132× faster than flat; the best blocked-only control was 1.387×. At 64 MiB, fusion was 1.746× versus 1.257× for blocking.
2. **Blocking alone is not reliably beneficial.** Several ARM blocked-only results were neutral or slower than flat. Extra tile loops and intermediate-array traffic can erase locality gains.
3. **Fusion is more robust across cache sizes.** The first Xeon allocation (480 MiB L3) showed up to 2.672× at 4 MiB per array; the later EPYC allocation (32 MiB L3) showed up to 2.132× at 16 MiB. These are different CPUs and must not be compared as a controlled CPU-vs-CPU ranking.
4. **ARM benefits are smaller and more variable.** The second Neoverse-N2 allocation showed a 10.2% best gain at 16 MiB and 5.8% at 64 MiB. The first allocation showed a larger 15.1% best gain at 16 MiB and 11.8% at 64 MiB. This spread reinforces the need for more repetitions and allocation fingerprints.
5. **The likely mechanism is reduced memory traffic, not cache expansion.** The fused circuit removes two full intermediate arrays from the data path. Cache-aware tile sizing may further tune this, but fusion is the dominant design change in this test.

Each profile used three timed repetitions on one allocation. The next stage should use randomized strategy order and at least three fresh allocations per architecture before promoting any speedup claim.

## Evidence

- [Workflow run](https://github.com/pirateal/MatrixFlow/actions/runs/52752011135)
- [x86-64 raw artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52752011135/artifacts/18241432888)
- [ARM64 raw artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52752011135/artifacts/18240603028)
- [First v2 baseline run](https://github.com/pirateal/MatrixFlow/actions/runs/52751499688)
