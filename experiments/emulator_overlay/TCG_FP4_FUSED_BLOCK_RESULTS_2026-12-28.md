# MatrixFlow Fused FP4 TCG-Like Block Results (2026-12-28)

## Result

**Correctness passed on x86-64 and ARM64. Fusing the bit-plane operations improved the FP4 path, but it did not produce a consistent speed advantage over scalar C.**

- Workflow: https://github.com/actions/runs/52287500329
- Source: `matrixflow_tcg_fp4_tcgblock_fused.c`
- Workflow: `.github/workflows/matrixflow-fp4-tcgblock-fused.yml`
- Final run: both jobs completed successfully; all generic FP4, fused FP4 and scalar checksums matched.

## Implementations compared

1. **Scalar C:** ordinary 64-bit operations, per-lane TCG-like block.
2. **Generic FP4:** bit-sliced 64-lane execution through the generic `eval64` evaluator.
3. **Fused FP4:** same bit-sliced data representation, but uses dedicated inlined bit-plane primitives for ADD, SUB, XOR, AND, OR, shifts, unsigned compare, NE and select. It avoids the generic opcode switch and blanket output clear for each operation.

The FP4 totals include one initial pack and final unpack. The scalar total uses native scalar values. All implementations execute the same block and are checked against identical output checksums.

## Measurements

### x86-64 — AMD EPYC 9V45 guest

| Profile | Generic FP4 (s) | Fused FP4 (s) | Scalar C (s) | Fused speedup |
|---|---:|---:|---:|---:|
| 1 tile | 0.003463 | 0.003080 | 0.003119 | 1.013× |
| 16 tiles | 0.011570 | 0.011510 | 0.011204 | 0.973× |
| 128 tiles | 0.032566 | 0.029982 | 0.025103 | 0.837× |

### ARM64 — Neoverse-V3 guest

| Profile | Generic FP4 (s) | Fused FP4 (s) | Scalar C (s) | Fused speedup |
|---|---:|---:|---:|---:|
| 1 tile | 0.005321 | 0.004483 | 0.002752 | 0.614× |
| 16 tiles | 0.019613 | 0.016676 | 0.009666 | 0.580× |
| 128 tiles | 0.045768 | 0.039813 | 0.021742 | 0.546× |

Checksums match for all profiles and both architectures:
- 1 tile: `9a6cb4f298b3af63`
- 16 tiles: `ee77da5a07a09a89`
- 128 tiles: `71d5f5d2f71e2438`

## Interpretation

Fusion helps relative to the generic FP4 evaluator, especially on ARM64, but the fused bit-sliced implementation still loses to native scalar C on the larger profiles. The x86-64 small profile is approximately tied; the larger x86 profile is slower. ARM64 remains substantially slower.

This is consistent with the compiler audit:
- GCC emits YMM/AVX-family code on x86-64 and Advanced SIMD on ARM64.
- The compiler vectorizes selected simple loops, but not all pack and bit-plane operations.
- The bit-sliced representation expands a single guest value into 64 separate plane words.
- A 64-bit scalar CPU operation is already a very efficient primitive; the bit-sliced model must amortize its plane work across many lanes to win.

The fused implementation removes avoidable generic dispatch and clearing overhead, but the remaining cost of operating across all 64 planes is still significant. This is not yet a viable general-purpose TCG block backend.

## Decision and next experiment

Keep the persistent bit-sliced arithmetic kernel as a specialised workload candidate. Do not integrate the current mixed-block evaluator into QEMU's general TCG path.

The next focused experiment should test a SIMD-native representation:
- x86-64: explicit AVX2 operations on groups of plane words, retaining the portable baseline.
- ARM64: NEON operations on groups of plane words; SVE can be a later optional path.
- Fuse whole basic blocks so values remain in vector registers as long as possible.
- Reduce the 64-plane 64-bit lane expansion overhead by comparing alternative lane widths and guest-word decomposition.
- Benchmark pack, kernel and unpack separately, and retain scalar differential checks.

The goal is not to force FP4 into every instruction. It is to identify a narrow execution subset and working-set shape where the MatrixFlow representation has a measured advantage after all conversion and data-movement costs.
