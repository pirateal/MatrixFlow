# Packed Q4_0 SIMD kernel laboratory

## Scope and format

This experiment moves beyond simulated PE loops to a packed low-bit dot-product kernel. It implements the integer dot-product core of the GGML Q4_0 × Q8_0 pairing.

GGML Q4_0 stores 32 four-bit values in 16 bytes plus a block scale. The low nibbles represent elements 0–15, the high nibbles elements 16–31, and decoded values are offset by 8. Q8_0 stores 32 signed bytes plus its scale. The benchmark uses the same nibble ordering and signed-value conversion, with both scales fixed to 1.0 so the experiment isolates the integer dot-product core. It does not claim to implement the complete floating-scale Q4_0/Q8_0 operation or Q4_K_M.

The implementation is standalone and does not patch or replace llama.cpp. This avoids changing the upstream runtime before correctness and performance are established.

## Kernels

- Scalar reference: exact signed integer dot over each 32-element block.
- x86 AVX2: unpack low/high nibbles, apply the Q4_0 -8 offset, use signed-byte sign/magnitude handling and AVX2 pairwise multiply-add.
- ARM64 NEON: unpack the same nibbles and use widening signed-byte multiplies with pairwise accumulation.

Each architecture-specific kernel is checked against the scalar reference before timing. Seven repetitions are measured and the median is reported. The workflow runs on Ubuntu 24.04 x86-64 and ARM64.

## Initial integer-core result (run 53082634487)

This first run isolated the integer dot core with unit scales. Its measurements are retained as a diagnostic only; the scaled benchmark below is the more representative result.

Both architecture jobs compiled, passed exact output comparison over 16,384 blocks (524,288 scalar products), and uploaded artifacts.

| Runner | Kernel | Median | Throughput | Relative to scalar |
|---|---|---:|---:|---:|
| x86-64 | Scalar reference | 0.2442 ms | 2.147 G elements/s | 1.00× |
| x86-64 | AVX2 maddubs | 0.0228 ms | 23.020 G elements/s | 10.72× |
| ARM64 | Scalar reference | 0.1615 ms | 3.246 G elements/s | 1.00× |
| ARM64 | NEON | 0.0477 ms | 10.984 G elements/s | 3.38× |

These are short, cache-resident integer microbenchmarks on virtualized GitHub runners. They are encouraging evidence that packed SIMD is a more productive direction than the earlier software PE loop simulation, but they are not transformer speedups. The numbers do not include quantization scale multiplication, weight/activation preparation, matrix scheduling, memory traffic, threading, or full graph execution.

## Full block-scale benchmark (run 53083068179)

The benchmark now converts each Q4_0 and Q8_0 FP16 block scale and applies their product to the block dot result before accumulation. Each result is checked against a scalar reference using a tight floating-point tolerance. This includes real scale handling, though it still uses deterministic synthetic block data rather than blocks quantized from a model tensor.

| Runner | Kernel | Median | Throughput | Relative to scalar |
|---|---|---:|---:|---:|
| x86-64 | Scalar scaled reference | 0.2016 ms | 2.600 G elements/s | 1.00× |
| x86-64 | AVX2 scaled dot | 0.0530 ms | 9.892 G elements/s | 3.80× |
| ARM64 | Scalar scaled reference | 0.1905 ms | 2.753 G elements/s | 1.00× |
| ARM64 | NEON scaled dot | 0.0678 ms | 7.735 G elements/s | 2.81× |

Both jobs passed over 16,384 blocks (524,288 products). The x86 job initially exposed a missing math-library link; the workflow was corrected to link `-lm`, and the subsequent run passed on both architectures.

## Relation to llama.cpp

The upstream GGML CPU implementation already has architecture-specific Q4_0 × Q8_0 dot-product kernels. Relevant source locations inspected:
- `ggml/src/ggml-cpu/arch/x86/quants.c`
- `ggml/src/ggml-cpu/arch/arm/quants.c`
- `ggml/src/ggml-cpu/quants.h`
- `ggml/src/ggml-cpu/ggml-cpu.c` (type-trait dispatch maps Q4_0 to `ggml_vec_dot_q4_0_q8_0` and Q8_0 activation blocks).

The upstream x86 function uses the same nibble unpacking, -8 offset, signed-byte multiply-add and per-block FP16 combined scale, then accumulates scaled partial dots in vector lanes. The ARM implementation includes NEON, SVE and (when available) I8MM paths. Our current AVX2/NEON kernels are independent implementations of the same mathematical operation, not direct calls to the upstream functions. A fair speed comparison requires building a pinned llama.cpp revision and invoking its exact `ggml_vec_dot_q4_0_q8_0` implementation on identical buffers. The first adapter build exposed two integration mistakes in sequence: a stale typed adapter declaration, then duplicate local block typedefs colliding with GGML's canonical definitions. The harness now includes upstream `quants.h` before using those types in the comparison build, while retaining local ABI-compatible types only for the standalone build. The corrected comparison is queued as run 53083959107; no claim of outperforming llama.cpp is made until both architectures pass correctness and timing.

Q4_K is a different 256-value super-block format with two FP16 super-scales (`d`, `dmin`), packed 6-bit sub-block scales/minima, and 4-bit values. Q4_K_M is a model quantization preset containing a mix of tensor types, not one uniform Q4_K tensor encoding. We will implement Q4_K only against the actual GGML layout and reference behavior.

## Reproduction

```sh
cc -O3 -std=c11 -Wall -Wextra -Werror -march=native q4_simd_bench.c -o q4_simd_bench -lm
./q4_simd_bench 16384 > q4-dot.json
python3 validate_q4_simd.py q4-dot.json
```

Workflow: `.github/workflows/matrixflow-q4-simd.yml`

Run: https://github.com/pirateal/MatrixFlow/actions/runs/53082634487

Branch: `matrixflow-ai-fabric-adaptive-array-v1`

## Engineering decision

Continue only if exact same-data comparisons and full-model tests justify the complexity. The likely integration point is the ggml CPU quantized dot/operator path with runtime-safe architecture dispatch and a scalar fallback. Do not use `-march=native` for a distributable runtime binary; it is used here only for runner-local benchmarking. The long-term goal of moving compute away from general-purpose CPU execution still requires a real accelerator backend.


## Upstream comparison build debugging (2027-01-01)

The pinned GGML CPU backend built successfully on both Ubuntu x86-64 and ARM64 in run 53083827389. MatrixFlow's independent kernels also compiled and passed the scaled scalar-reference checks in that run. The comparison adapter then failed at compile time because its local Q4_0/Q8_0 typedefs collided with the canonical typedefs pulled in by GGML's `quants.h`.

The harness was corrected so that:
- In the upstream-comparison build, GGML's `quants.h` supplies the canonical block types and function declaration.
- In the standalone build, the local ABI-checked block definitions remain available.
- The adapter accepts opaque pointers and passes the exact GGML block strides (18 and 34 bytes).

The follow-up run is **53083959107**. The previous failed run is not performance evidence against GGML; it did not execute the upstream comparison. Continue to require numerical agreement before accepting timing results.


## Q4_0 upstream generic validation and Q4_K expansion (2027-01-01)

The x86 run in 53083998476 exposed a discrepancy in the architecture-dispatch symbol: its output was zero while the scalar reference was nonzero. The ARM64 dispatch implementation matched. To keep the cross-architecture reference stable, the harness now compares against GGML's explicitly exported generic Q4_0 function (`ggml_vec_dot_q4_0_q8_0_generic`) rather than the architecture-dispatch entry point. The architecture-dispatch discrepancy is recorded as unresolved; do not interpret the x86 zero as a valid performance result.

A new `q4_k_dot_bench.c` test implements the Q4_K × Q8_K block dot formula independently: unpack the 6-bit scale/min metadata, expand packed 4-bit values, apply per-32-value scales, and apply the Q4_K minimum correction using Q8_K group sums. It obtains valid packed blocks from the pinned GGML quantizers, then checks the MatrixFlow scalar implementation against `ggml_vec_dot_q4_K_q8_K_generic` before timing both. The workflow builds and runs this test on Ubuntu x86-64 and ARM64 (run 53084368561). This is a correctness/benchmark harness, not yet an optimized SIMD Q4_K kernel or a full-model inference integration.
