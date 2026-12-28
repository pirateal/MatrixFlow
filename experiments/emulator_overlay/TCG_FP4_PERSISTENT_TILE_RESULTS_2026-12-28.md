# MatrixFlow Persistent FP4 Execution Tile — Benchmark Results (2026-12-28)

## Result

**PASS: all three recurrent workload profiles produced identical FP4 and scalar C checksums. The persistent bit-sliced implementation measured 3.6×–5.3× faster than the scalar reference on this runner.**

- Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52286159630
- Artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52286159630/artifacts/18046666300
- Source: `matrixflow_tcg_fp4_persistent_tiles.c`
- Workflow: `.github/workflows/matrixflow-persistent-fp4-tiles.yml`
- Commit containing corrected benchmark: `50d62d8fad497a4adceb471d11f60e9cef97ede8`

## Runner and build

- GitHub-hosted Ubuntu 24.04 runner.
- CPU reported by guest: AMD EPYC 9V45 96-Core Processor.
- Visible cache: L1D 96 KiB (2 instances), L2 2 MiB (2 instances), shared L3 32 MiB.
- AVX2 and AVX-512 flags are exposed. The source uses portable C bit-plane operations and does not explicitly call AVX intrinsics.
- Compiler: `cc -O3 -march=native -std=c11 -Wall -Wextra -Werror`.

These are guest-visible VM properties; they do not establish exclusive physical host resources or a dedicated 96-core allocation.

## Workload

The test packs 64 independent 64-bit values into 64 bit planes once. It then executes a dependent 14-operation chain repeatedly, with each round consuming the preceding round's result. The second operand remains resident as a separate bit-sliced word. The final state is unpacked once.

Operation chain:

1. ADD
2. XOR
3. SHL 3
4. SUB
5. OR
6. SAR 2
7. AND
8. ADD
9. ULT
10. XOR
11. SHR 5
12. ADD
13. NE
14. OR

The scalar C reference executes the same recurrent chain for each 64-bit lane. Compiler barriers prevent the repeated state transitions from being optimized away. The bit-sliced path uses a memory compiler barrier per tile-round for the same reason. The benchmark compares final checksums and fails if they differ.

The profiles are deliberately short and bounded:

- 1 tile × 20,000 rounds = 1.28 million 64-bit value-rounds.
- 16 tiles × 4,000 rounds = 4.096 million value-rounds.
- 128 tiles × 1,000 rounds = 8.192 million value-rounds.

Each value-round performs 14 operations. A value-round is one 64-bit state advanced through the complete 14-operation chain; it is not a single instruction.

## Measurements

| Profile | FP4 pack (s) | FP4 kernel (s) | FP4 unpack (s) | FP4 total (s) | Scalar total (s) | FP4 value-rounds/s (M) | Scalar value-rounds/s (M) | FP4 speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 tile | 0.0000229 | 0.0055007 | 0.0000021 | 0.0055257 | 0.0292479 | 231.65 | 43.76 | 5.29× |
| 16 tiles | 0.0003418 | 0.0182210 | 0.0000314 | 0.0185942 | 0.0904353 | 220.28 | 45.29 | 4.86× |
| 128 tiles | 0.0028824 | 0.0531808 | 0.0002421 | 0.0563054 | 0.2041539 | 145.49 | 40.13 | 3.63× |

All three final checksums match exactly:

- 1 tile: `002020af6e248a66`
- 16 tiles: `ad69c230a2f18bb7`
- 128 tiles: `35d08c74b688694b`

Multiplying value-round throughput by 14 gives an approximate operation-equivalent rate of 2.04–3.24 billion guest operations/s for the FP4 path in these particular chain workloads. This is not a general instruction throughput claim and should not be compared to unrelated benchmark results.

## Important measurement correction

The first run of the persistent benchmark used independent repeated chains that reset to the same input each round. The scalar compiler eliminated most of that redundant work, producing implausibly small scalar timings. Those preliminary numbers are invalid and are not used above.

The corrected benchmark makes the chain recurrent: every round consumes the prior round's output. It also uses compiler barriers to preserve the measured work. The corrected source and workflow passed on the run linked above.

## Interpretation

This is the first measured positive result for the MatrixFlow FP4 bit-sliced software circuit model in this TCG-adapter line of work.

The key property is **representation reuse**:
- Conversion occurs once at the start.
- The 64-lane bit-sliced state stays in the tile through multiple dependent operations.
- The final conversion occurs once at the end.
- Carry propagation and Boolean operations run on packed lane masks.

The result supports investigating persistent CPU-resident FP4 execution tiles. It does not yet prove a QEMU application speedup, a universal speedup over scalar code, or a physical programmable circuit in CPU cache. The benchmark is a narrow arithmetic microbenchmark on one shared VM and one CPU family.

## Next validation

1. Repeat the same benchmark on a second runner family and, if possible, a self-hosted known CPU.
2. Add a scalar and FP4 workload with multiple independent accumulators and realistic TCG basic-block shapes.
3. Add explicit AVX2/AVX-512 variants only after preserving the portable baseline.
4. Record cycles, instructions, branches, cache misses, and memory traffic where available.
5. Add a persistent-tile QEMU TCG adapter prototype for a narrow arithmetic-only subset, retaining the existing TCI fallback and differential validation.

Do not integrate this as the default QEMU backend until end-to-end guest workloads confirm a benefit.


## Cross-architecture validation — ARM64

A second workflow ran the same source and workload profiles on a GitHub-hosted ARM64 runner.

- Workflow: https://github.com/actions/runs/52286540933
- Repository workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52286540933
- Artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52286540933/artifacts/18046276625
- Commit adding the ARM64 workflow: `3dcfb6b582a92927550f8bcac7791d0dcf34e3a9`
- Runner image: Ubuntu 24.04 ARM64.
- Guest-visible CPU: ARM Neoverse-N2, four visible cores.
- Guest-visible cache: L1 data 64 KiB/core, L1 instruction 64 KiB/core, L2 unified 1 MiB/core, shared L3 128 MiB.
- Compiler: `cc -O3 -march=native -std=c11 -Wall -Wextra -Werror`.

| Profile | FP4 total (s) | Scalar total (s) | FP4 value-rounds/s (M) | Scalar value-rounds/s (M) | FP4 speedup |
|---|---:|---:|---:|---:|---:|
| 1 tile | 0.0093378 | 0.0370733 | 137.08 | 34.53 | 3.97× |
| 16 tiles | 0.0295205 | 0.1184477 | 138.75 | 34.58 | 4.01× |
| 128 tiles | 0.0613840 | 0.2367408 | 133.46 | 34.60 | 3.86× |

All three ARM64 checksums match the scalar reference and the earlier x86-64 checksums exactly:
- 1 tile: `002020af6e248a66`
- 16 tiles: `ad69c230a2f18bb7`
- 128 tiles: `35d08c74b688694b`

### Cross-architecture interpretation

The same portable C implementation, with `-march=native` allowing compiler targeting for each runner, measured 3.63×–5.29× on the AMD EPYC x86-64 runner and 3.86×–4.01× on the ARM Neoverse-N2 runner. The ARM64 run independently confirms correctness and a speed advantage for these exact recurrent bit-sliced workloads.

This is evidence that the approach is not dependent on x86-specific instructions. It is not a controlled same-frequency or same-power comparison: the runners are different virtualized environments, and CPU clocks, host contention, and physical allocation are not established. It also does not isolate the cause of the speedup or demonstrate explicit SIMD instructions. No AVX or SVE intrinsics are called directly.

### Updated next validation

1. Add multiple independent accumulators and representative TCG basic-block mixes to test instruction-level scheduling and hide serial carry-chain latency.
2. Add a scalar reference using the same loop structure and measure multiple repetitions with median/dispersion, while preserving checksums.
3. Inspect generated x86-64 and AArch64 assembly to determine which compiler vectorization and bit-manipulation instructions are actually used.
4. Add hardware performance counters where permitted; keep unavailable counters explicitly marked rather than inferred.
5. Only then build a narrow QEMU TCG arithmetic integration prototype with TCI fallback and differential validation.
