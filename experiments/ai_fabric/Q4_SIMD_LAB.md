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

## GitHub Actions run 53082634487

Both architecture jobs compiled, passed exact output comparison over 16,384 blocks (524,288 scalar products), and uploaded artifacts.

| Runner | Kernel | Median | Throughput | Relative to scalar |
|---|---|---:|---:|---:|
| x86-64 | Scalar reference | 0.2442 ms | 2.147 G elements/s | 1.00× |
| x86-64 | AVX2 maddubs | 0.0228 ms | 23.020 G elements/s | 10.72× |
| ARM64 | Scalar reference | 0.1615 ms | 3.246 G elements/s | 1.00× |
| ARM64 | NEON | 0.0477 ms | 10.984 G elements/s | 3.38× |

These are short, cache-resident integer microbenchmarks on virtualized GitHub runners. They are encouraging evidence that packed SIMD is a more productive direction than the earlier software PE loop simulation, but they are not transformer speedups. The numbers do not include quantization scale multiplication, weight/activation preparation, matrix scheduling, memory traffic, threading, or full graph execution.

## Relation to llama.cpp

The upstream GGML CPU implementation already has architecture-specific Q4_0 × Q8_0 dot-product kernels. Relevant source locations inspected:
- `ggml/src/ggml-cpu/arch/x86/quants.c`
- `ggml/src/ggml-cpu/arch/arm/quants.c`
- `ggml/src/ggml-cpu/quants.h`
- `ggml/src/ggml-cpu/ggml-cpu.c` (type-trait dispatch maps Q4_0 to `ggml_vec_dot_q4_0_q8_0` and Q8_0 activation blocks).

The next qualification step is a same-data comparison against the exact upstream functions, including the FP16 block scales, then a Q4_K/Q4_K_M investigation. The current microbenchmark does not compare its throughput directly with llama.cpp's kernels and must not be presented as outperforming llama.cpp.

## Reproduction

```sh
cc -O3 -std=c11 -Wall -Wextra -Werror -march=native q4_simd_bench.c -o q4_simd_bench
./q4_simd_bench 16384 > q4-dot.json
python3 validate_q4_simd.py q4-dot.json
```

Workflow: `.github/workflows/matrixflow-q4-simd.yml`

Run: https://github.com/pirateal/MatrixFlow/actions/runs/53082634487

Branch: `matrixflow-ai-fabric-adaptive-array-v1`

## Engineering decision

Continue only if exact same-data comparisons and full-model tests justify the complexity. The likely integration point is the ggml CPU quantized dot/operator path with runtime-safe architecture dispatch and a scalar fallback. Do not use `-march=native` for a distributable runtime binary; it is used here only for runner-local benchmarking. The long-term goal of moving compute away from general-purpose CPU execution still requires a real accelerator backend.
