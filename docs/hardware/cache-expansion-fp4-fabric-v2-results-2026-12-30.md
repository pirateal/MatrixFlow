# Cache expansion + FP4 logic v2 — first x86-64 / ARM64 results

**Workflow:** [run 52751499688](https://github.com/pirateal/MatrixFlow/actions/runs/52751499688)  
**Branch:** `matrixflow-cache-expansion-fp4-fabric-v2`  
**Commit tested:** `6cdfb0525cac6de2f33b4113a58e91a281d2bc36`  
**Result:** both architecture jobs passed; all exhaustive logic checks, all 30 tile/working-set output comparisons per architecture, and both evidence uploads succeeded.

## What was tested

The benchmark represents two independent FP4 values in each byte. It exhaustively tests all 16 two-input Boolean truth tables against a scalar reference for every pair of input bytes (65,536 pairs per truth table).

A three-gate circuit then applies XOR, XNOR and OR:

- `LUT2(A, B, 0x6)`
- `LUT2(stage1, C, 0x9)`
- `LUT2(stage2, B, 0xE)`

The flat baseline writes each intermediate array in a separate full-array pass. The tiled implementation fuses all three stages within one tile and writes only the final result. Each tile size is tested at 4 KiB, 16 KiB, 64 KiB, 256 KiB, 1 MiB and 4 MiB. Per-array input sizes are 256 KiB, 1 MiB, 4 MiB, 16 MiB and 64 MiB. Each timing is the median of three repetitions.

Every output was compared byte-for-byte and by checksum against the flat baseline.

## Actual runner inventory

| Property | x86-64 | ARM64 |
|---|---|---|
| CPU | Intel Xeon 6975P-C | Arm Neoverse-N2 |
| Visible CPUs | 4 (2 cores / 4 threads) | 4 cores / 4 threads |
| L1 data | 48 KiB per core | 64 KiB per core |
| L2 | 2 MiB per core | 1 MiB per core |
| Shared L3 | 480 MiB | 128 MiB |
| VM environment | Amazon / KVM | Microsoft |
| ISA features | AVX2, AVX-512, AMX reported | NEON, SVE, SVE2 |

These are the guest-visible properties of these particular allocations, not permanent properties of the runner labels.

## Best observed tile per working-set size

Speedup is flat-baseline median time divided by tiled median time. Values above 1.0 favour the tiled pipeline.

| Per-array size | x86 best tile | x86 speedup | ARM best tile | ARM speedup |
|---:|---:|---:|---:|---:|
| 256 KiB | 256 KiB | 1.360× | 256 KiB | 1.008× |
| 1 MiB | 4 MiB | 2.374× | 4 MiB | 1.049× |
| 4 MiB | 4 MiB | 2.672× | 4 MiB | 1.064× |
| 16 MiB | 16 KiB | 2.542× | 16 KiB | 1.151× |
| 64 MiB | 1 MiB | 2.333× | 16 KiB | 1.118× |

At 64 MiB per array, x86 flat time was 32.631 ms versus 13.987 ms for the best tiled result (2.333×). ARM flat time was 27.928 ms versus 24.986 ms (1.118×).

## Interpretation

1. **The fused circuit pipeline is the main signal.** It avoids writing and rereading two full intermediate arrays. The speedup should not be attributed solely to fitting a tile into cache.
2. **The x86 allocation shows a large gain**, between 2.33× and 2.67× for 1–64 MiB per-array sizes. This runner exposed a large 480 MiB shared L3.
3. **The ARM allocation shows a smaller but consistent gain at larger sizes**, reaching 15.1% at 16 MiB and 11.8% at 64 MiB. The runner exposed 128 MiB shared L3.
4. The optimal tile is not monotonic with working-set size. A single fixed tile policy is not yet justified.
5. The experiment does not reserve or enlarge physical cache. It measures cache-aware software tiling and intermediate-data reuse.
6. This is one allocation per architecture with three timed repetitions, not a multi-allocation repeatability study. VM scheduling, compiler decisions, CPU frequency and host contention remain possible influences.

## Evidence

- [Workflow run and step results](https://github.com/pirateal/MatrixFlow/actions/runs/52751499688)
- [ARM64 raw artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52751499688/artifacts/18242020044)
- [x86-64 raw artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52751499688/artifacts/18241621533)

## Next experiment

- Repeat on at least three fresh x86-64 and three fresh ARM64 allocations.
- Randomise baseline and tile execution order to reduce order/thermal bias.
- Add a no-fusion tiled control to separate cache blocking gains from fusion gains.
- Add cache-topology-guided tile selection, while retaining the full tile sweep as the control.
- Extend the circuit to configurable truth-table descriptors and a composed 4-bit ALU, then measure circuits per second and bytes moved as well as end-to-end time.
