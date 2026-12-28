# MatrixFlow FP4 SIMD Across Independent Tiles — Results — 2026-12-28

## Validation

<https://github.com/actions/runs/52288751960>

Both GitHub Actions jobs passed:
- Ubuntu 24.04 x86-64: AMD EPYC 9V45 guest, 4 vCPUs.
- Ubuntu 24.04 ARM64: Neoverse-V3 guest.

All three recurrent mixed-block profiles produced identical FP4 and scalar checksums on both architectures:
- 1 tile: `9a6cb4f298b3af63`
- 16 tiles: `ee77da5a07a09a89`
- 128 tiles: `71d5f5d2f71e2438`

## x86-64 measurements

| Tiles | Rounds | FP4 pack + kernel | Scalar C | FP4/scalar |
|---:|---:|---:|---:|---:|
| 1 | 12,000 | 0.025056 s | 0.000289 s | 0.012× |
| 16 | 2,500 | 0.015015 s | 0.001025 s | 0.068× |
| 128 | 700 | 0.040417 s | 0.002392 s | 0.059× |

## ARM64 measurements

| Tiles | Rounds | FP4 pack + kernel | Scalar C | FP4/scalar |
|---:|---:|---:|---:|---:|
| 1 | 12,000 | 0.019145 s | 0.000939 s | 0.049× |
| 16 | 2,500 | 0.016343 s | 0.003084 s | 0.189× |
| 128 | 700 | 0.035625 s | 0.007003 s | 0.197× |

FP4 total includes the plane-major pack conversion. Kernel-only time is available in the raw JSON artifact.

## Compiler vectorization evidence

Artifacts:
- x86-64: <https://github.com/pirateal/MatrixFlow/actions/runs/52288751960/artifacts/18048345447>
- ARM64: <https://github.com/pirateal/MatrixFlow/actions/runs/52288751960/artifacts/18046702287>

GCC's optimization report confirms that multiple inner tile loops were vectorized:
- x86-64: 32-byte vectors (and some 16-byte vector versions).
- ARM64: 16-byte vectors and variable-length vector loops.

This confirms SIMD code generation for selected loops, not that the whole FP4 block executes as one vector operation. The carry dependency remains serial over the 64 significance planes.

## Engineering conclusion

**Correctness passed; performance did not.** Compiler auto-vectorization across independent tiles was confirmed, but the complete FP4 block remains slower than the scalar C reference by approximately 14.7×–83.3× on x86-64 and 5.1×–20.4× on ARM64 in these profiles.

Likely costs include the 64-plane carry recurrence, repeated plane-major temporary traffic, intermediate array materialization, and the fact that the scalar reference is a compact sequence of native 64-bit arithmetic operations. The vectorization report alone is not a performance result.

This experiment rejects the simple proposition that changing to plane-major layout and vectorizing the independent tile loops is sufficient to accelerate this mixed TCG-like block. It does not reject persistent bit-sliced execution for workloads that can amortize representation and scheduling costs or use larger batches of logic operations.

## Next engineering direction

Do not widen the benchmark or add more tiles yet. First reduce data movement and temporary materialization:
1. Fuse the complete block into a tile-major state update while retaining plane-major working storage only where needed.
2. Measure cache traffic and working-set size separately from arithmetic.
3. Compare a native scalar kernel, the current auto-vectorized kernel, and a fused bit-plane kernel with identical inputs and end-to-end timing.
4. Keep the scalar fallback for small tile counts; only dispatch to a vector path if measured crossover exists.

The experiment's main result is a useful negative: compiler SIMD is present, but the current FP4 representation and block schedule do not yet convert that SIMD into an end-to-end speedup.
