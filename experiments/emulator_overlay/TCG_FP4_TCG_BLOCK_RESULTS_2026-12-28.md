# MatrixFlow FP4 TCG-Like Block Benchmark Results (2026-12-28)

## Executive result

**Correctness passed on both x86-64 and ARM64. The earlier multi-accumulator speed advantage did not carry over to this more realistic mixed execution block.**

- Workflow: https://github.com/actions/runs/52286960326
- Source: `matrixflow_tcg_fp4_tcgblock.c`
- Workflow: `.github/workflows/matrixflow-fp4-tcgblock.yml`
- Both jobs compiled, ran all three profiles, matched scalar checksums, and completed successfully.

This is an important negative performance result. It narrows the useful operating region for persistent FP4 execution: long homogeneous arithmetic chains benefit, but a mixed block with loads, temporary reuse, compares, selects and stores is much less favourable.

## Workload

Each 64-lane tile executes a small TCG-like basic block, repeated over a persistent memory-resident tile:

1. Load the current memory value and a second input.
2. Independent ADD and XOR expressions.
3. Shift and unsigned comparison.
4. Predicate-controlled select.
5. Dependent ADD, XOR and SUB operations with temporary reuse.
6. OR, AND and logical shift.
7. Second comparison and select.
8. Final ADD and store back to the tile memory value.

The FP4 version keeps the data bit-sliced across iterations. The scalar version executes the same block per 64-bit lane. The output memory values are unpacked and compared through aggregate checksums.

The select operation uses the comparison result's lane mask to choose each bit plane. This is a software predication operation, not a hardware branch.

Profiles:
- 1 tile × 12,000 rounds = 0.768 million lane-blocks.
- 16 tiles × 2,500 rounds = 2.56 million lane-blocks.
- 128 tiles × 700 rounds = 5.7344 million lane-blocks.

## Measurements

### x86-64 — AMD EPYC 9V45 guest

| Profile | FP4 total (s) | Scalar total (s) | FP4 M lane-blocks/s | Scalar M lane-blocks/s | FP4/scalar |
|---|---:|---:|---:|---:|---:|
| 1 tile | 0.002856 | 0.003029 | 268.94 | 253.56 | 1.061× |
| 16 tiles | 0.010144 | 0.010227 | 252.36 | 250.33 | 1.008× |
| 128 tiles | 0.024799 | 0.023155 | 231.24 | 247.65 | 0.934× |

### ARM64 — Neoverse-V3 guest

| Profile | FP4 total (s) | Scalar total (s) | FP4 M lane-blocks/s | Scalar M lane-blocks/s | FP4/scalar |
|---|---:|---:|---:|---:|---:|
| 1 tile | 0.004480 | 0.002464 | 171.43 | 311.73 | 0.550× |
| 16 tiles | 0.015211 | 0.008717 | 168.30 | 293.66 | 0.573× |
| 128 tiles | 0.036007 | 0.019571 | 159.26 | 293.00 | 0.544× |

All three checksums matched across both architectures:
- 1 tile: `9a6cb4f298b3af63`
- 16 tiles: `ee77da5a07a09a89`
- 128 tiles: `71d5f5d2f71e2438`

## Interpretation

The arithmetic-only persistent benchmark had shown approximately 3.6×–5.9× speedups. This mixed block instead ranges from 0.934×–1.061× on the x86 guest and 0.544×–0.573× on the ARM guest.

The result indicates that the arithmetic-only advantage is not a general property of all TCG-like blocks. Likely costs now matter more:
- The scalar compiler can map ordinary integer operations directly to host instructions.
- The bit-sliced path expands each guest operation across 64 bit planes.
- Comparison, select, temporary copies and block bookkeeping add data movement.
- The current software adapter invokes a generic operation evaluator and materializes intermediate bit-plane values.
- The block's memory operations are represented by copying bit-sliced tile state; this does not yet model a full QEMU memory subsystem or realistic cache hierarchy.

These are plausible cost centres, not yet isolated by counters or assembly inspection. The GitHub runners are virtualized; their guest-visible CPU models do not prove dedicated physical allocation.

## Engineering decision

Do **not** integrate the current FP4 evaluator as a general-purpose TCG backend based on the arithmetic-only results. Keep the persistent arithmetic path as a specialised kernel candidate.

The next step is a compiler-code-generation audit:
- Emit optimized assembly for x86-64 and AArch64.
- Record vectorization diagnostics.
- Identify whether the compiler uses AVX2/AVX-512 or NEON/SVE for the plane operations.
- Inspect the hot block for function calls, spills, redundant clears/copies and scalarized loops.
- Use those findings to decide whether to build fused block-level bit-plane operations rather than dispatching each IR operation through the generic evaluator.

Any optimization must preserve the scalar differential oracle and rerun all three profiles on both architectures.
