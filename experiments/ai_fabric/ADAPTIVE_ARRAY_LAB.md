# MatrixFlow adaptive transformer array laboratory

## Objective

Find array organizations suited to individual transformer operators instead of assuming one fixed PE shape is best. This is a CPU-executable reference experiment on GitHub-hosted Ubuntu x86-64 and ARM64 runners. It models PE tiles and local output accumulators; it is **not** physical FPGA execution and does not move work off the CPU by itself.

## Initial workload family

The first sweep uses Qwen2.5-0.5B-like dimensions (hidden size 896, intermediate size 4864):
- hidden projection: M in {1, 16, 64}, N=896, K=896;
- fused QKV projection: M in {1, 16, 64}, N=2688, K=896;
- fused gate+up projection: M in {1, 16, 64}, N=9728, K=896;
- down projection: M in {1, 16, 64}, N=896, K=4864;
- small attention-head product: 64x64x64.

These are representative matrix shapes derived from the model's published dimensions, not a trace of every operator executed by llama.cpp. A later GGUF graph/operator inspection will validate exact dimensions, quantization blocks and execution order.

## Array candidates

The benchmark compares a contiguous scalar i-k-j reference with output-stationary PE tiles:
- 2x2, 4x4, 8x8, 16x4, 4x16 and 16x16;
- K blocking of 64 and 256 for selected tile shapes.

Every candidate computes signed INT8 x INT8 into INT32 and must match the scalar output checksum exactly before timing is accepted. Three runs are sorted and the median is reported. The script identifies the fastest measured candidate per shape; it does not assume the same array wins every layer.

## GitHub Actions run 53081664198

Both adaptive-array jobs and both transformer-baseline jobs completed successfully on Ubuntu 24.04 x86-64 and ARM64.

### Adaptive array findings

All 13 workload shapes passed exact checksum comparison on both architectures. However, **none of the software PE-tile candidates beat the scalar i-k-j baseline**.

| Runner | Median slowdown of best PE candidate across shapes | Range |
|---|---:|---:|
| Ubuntu x86-64 | 13.5x | 6.1x–16.9x |
| Ubuntu ARM64 | 5.65x | 4.9x–6.8x |

The 16x16 tile was often the fastest among the PE simulations, but still slower than the scalar baseline. This indicates that the current nested PE loops and accumulator handling are expensive in software, while the compiler can optimize/vectorize the contiguous scalar loop effectively. It is a useful negative result: changing the simulated array geometry alone does not create acceleration.

### Real transformer CPU baseline

The pinned Qwen2.5-0.5B-Instruct Q4_K_M GGUF model was downloaded and SHA-256 verified on both runners. llama.cpp's benchmark tool completed at two threads:

| Runner | Prompt processing (pp128) | Token generation (tg64) |
|---|---:|---:|
| Ubuntu x86-64 (AMD EPYC 9V74) | 272.03 tok/s | 59.67 tok/s |
| Ubuntu ARM64 (Neoverse-class, SVE2/i8mm) | 77.64 tok/s | 44.51 tok/s |

llama-bench labels the model family in its output as "qwen2 1B Q4_K - Medium" and reports 494.03M parameters / 373.71 MiB. The benchmark job used the pinned Qwen2.5-0.5B-Instruct Q4_K_M file (the 494M-parameter class); preserve this distinction when interpreting the generic llama-bench display label. These are baseline measurements only; no MatrixFlow kernel is integrated into llama.cpp yet.

## Interpretation and next engineering step

The benchmark is a topology/loop-organization exploration, not a claim of hardware acceleration. It still runs on CPU cores. Compiler vectorization and SIMD make the scalar baseline substantially faster than the current software PE simulation.

The next step is **not** to add still more naïve PE loop shapes. It is to build genuinely different kernels:
1. inspect GGUF metadata and llama.cpp/ggml operator traces to obtain exact per-layer shapes, quantization block formats and prefill/decode behavior;
2. implement packed INT4/FP4 dot-product kernels with native x86 AVX2/AVX-512 and ARM NEON/SVE/i8mm paths;
3. compare those kernels against llama.cpp's existing optimized quantized kernels using identical weights, layouts and thread counts;
4. integrate only winning kernels behind a ggml backend/operator dispatch with a safe fallback;
5. run full-model A/B benchmarks for prefill, single-token generation, memory use and correctness.

Only integration plus full-model A/B measurements can establish end-to-end inference gains. True processing offload requires a real accelerator backend; software array organization alone does not provide it.

## Running locally

```sh
cc -O3 -std=c11 -Wall -Wextra -Werror -march=native adaptive_array_bench.c -o adaptive_array_bench
./adaptive_array_bench > adaptive-array.json
python3 validate_adaptive_array.py adaptive-array.json
```

Artifacts from the x86 and ARM GitHub jobs include JSON results and runner metadata. Compare winners per shape and architecture, not just aggregate throughput.
