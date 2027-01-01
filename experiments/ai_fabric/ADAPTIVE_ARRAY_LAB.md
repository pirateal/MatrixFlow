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

## Interpretation

The benchmark is a topology/loop-organization exploration, not a claim of hardware acceleration. It still runs on CPU cores. Compiler vectorization and SIMD can make the scalar baseline faster than a software PE simulation. If a PE candidate wins, it is a kernel-level result only and must be reproduced inside a real inference runtime before claiming model-level improvement.

The next engineering stage is packed low-bit dot products (INT4/FP4), native SIMD implementations for x86 and ARM, then a llama.cpp/ggml operator integration with fallback. Only that integration plus full-model A/B measurements can establish end-to-end inference gains. True processing offload requires a real accelerator backend; software array organization alone does not provide it.

## Running locally

```sh
cc -O3 -std=c11 -Wall -Wextra -Werror -march=native adaptive_array_bench.c -o adaptive_array_bench
./adaptive_array_bench > adaptive-array.json
python3 validate_adaptive_array.py adaptive-array.json
```

Artifacts from the x86 and ARM GitHub jobs include JSON results and runner metadata. Compare winners per shape and architecture, not just aggregate throughput.
