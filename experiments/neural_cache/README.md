# MatrixFlow Neural Cache Engine — Six CPU Runner Experiment

This experiment compares CPU-only low-bit inference and a MatrixFlow packed-weight lookup-table kernel across six independent GitHub-hosted runners.

## Runner matrix

| Runner | Engine | Workload |
|---|---|---|
| x86-64 | llama.cpp | Qwen2.5-0.5B Q4_K_M, 1 thread |
| x86-64 | llama.cpp | Qwen2.5-0.5B Q4_K_M, 4 threads |
| ARM64 | llama.cpp | Qwen2.5-0.5B Q4_K_M, 1 thread |
| ARM64 | llama.cpp | Qwen2.5-0.5B Q4_K_M, 4 threads |
| x86-64 | microsoft/BitNet | BitNet-b1.58-2B-4T, I2_S, 4 threads |
| ARM64 | microsoft/BitNet | BitNet-b1.58-2B-4T, I2_S, 4 threads |

Every runner also records CPU/cache topology and executes the native packed-INT4 microbenchmark.

## What is measured

- llama.cpp prefill and token-generation throughput (pp512/tg128), plus an actual generated response.
- BitNet's official end-to-end benchmark and a real generated response.
- Direct signed-INT4 unpack/multiply versus a four-weight bit-plane lookup-table dot product.
- CPU architecture, thread count, cache sizes, cache line size, logical CPU count and memory.
- Exact output equality between the direct and LUT microkernels.

The LUT implementation is inspired by T-MAC's lookup-table approach. It is a MatrixFlow prototype, not a reproduction of Microsoft's optimized T-MAC kernel. Its speedup must be measured, not assumed.

## CPU-only guarantees

The workflow sets `CUDA_VISIBLE_DEVICES=""` and `GGML_CUDA=OFF`. llama.cpp is built with CUDA disabled. No GPU runner or hosted inference API is used.

## Interpretation

The Qwen tests are cross-architecture and thread-count comparisons. BitNet is a different model architecture and quantization format, so its token rate is not a direct apples-to-apples speed comparison against Qwen. The packed INT4 microbenchmark isolates a kernel technique and is not itself an LLM token-rate measurement.

GitHub-hosted x86 and ARM machines are not necessarily identical CPU generations or cache configurations. Always interpret results alongside the captured topology. Results from one workflow run are exploratory measurements, not universal hardware claims.
