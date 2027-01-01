# Upstream CPU inference and multi-runner research

Date: 2027-01-01  
Branch: `matrixflow-ai-fabric-adaptive-array-v1`

## Executive decision

Stop treating hand-written software PE arrays as the primary route to faster CPU inference. MatrixFlow's next useful layer should be an **adaptive runtime and topology-aware scheduler** that selects proven backend kernels, data layouts, quantization formats, and cache working sets per operator and per runner. Keep a small set of MatrixFlow kernels only where measurements show a real end-to-end win.

The optimization target is useful model work per CPU cycle, not simulated PE count. All performance claims must distinguish microkernel speed from full-model prefill and decode.

## Research findings

### ik_llama.cpp

Repository: https://github.com/ikawrakow/ik_llama.cpp

This fork contains substantial CPU-specific quantization and repacking work: IQK formats, AVX2/AVX-512/NEON paths, trellis quantization, and row-interleaved representations. Its README documents 16-row interleaved formats such as `IQ4_KS_R16`, `IQ3_KS_R16`, `IQ5_KS_R16`, and AVX-512-oriented `Q8_K_R16` / `Q8_0_R16` conversion paths. The important idea is to amortize unpacking and setup across multiple output rows, rather than decoding the same quant blocks repeatedly.

Caveat: the fork says it diverged substantially from upstream. Its row-repacking option also has format/backend limitations; in particular, do not assume K-quants become GPU-friendly after repacking. Benchmark CPU-only first and inspect exactly which tensors are repacked.

Plan: build and benchmark it as a separate engine against pinned upstream llama.cpp on identical model files, prompt lengths, thread counts, and runners. Do not cherry-pick fork code before proving which path wins and checking its license/maintenance implications.

### Arm KleidiAI

Repository: https://github.com/ARM-software/kleidiai  
llama.cpp build guide: https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md  
Arm integration walkthrough: https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/kleidiai_integration/

KleidiAI provides architecture-specific microkernels and packing routines for Arm. llama.cpp exposes it through `GGML_CPU_KLEIDIAI=ON` on AArch64. Runtime selection depends on CPU features, operation type, tensor type, shape, and backend priority. A successful build or a KleidiAI tensor buffer message does not prove every operation used a KleidiAI kernel.

The MatrixFlow ARM runner reported dotprod, i8mm, SVE/SVE2 support in the latest build logs, but SME was not available. That makes SME2 headline claims inapplicable to this runner. Test the actual available ISA and inspect runtime dispatch where possible.

### mistral.rs CPU benchmark

Report: https://github.com/EricLBuehler/mistral.rs/blob/master/releases/v0.9.0/report.md

The v0.9 report compares CPU-only inference with llama.cpp on an Arm GB10 and Intel Sapphire Rapids. It reports decode gains that grow with context length, with a described KV-cache streaming strategy that keeps output accumulators in registers. This is a promising design lead for long-context decode.

Caveats: the engines use best measured configurations and the reported ISQ quantization is not necessarily bit-identical to GGUF Q4_K_M. Reproduce only after matching model, quantization, thread affinity, context depth, and runtime settings. Keep prefill and decode results separate.

### Other useful references

- Arm paper, *Highly Optimized Kernels and Fine-Grained Codebooks for LLM Inference on Arm CPUs*: https://arxiv.org/abs/2501.00032. Relevant techniques include multi-row operand reuse, interleaved layouts, and amortized weight unpacking.
- neonpilot: https://github.com/SebAustin/neonpilot. Useful model for ISA-aware runtime tuning, staged benchmarks, and recording reusable configuration presets.
- llama.cpp upstream: https://github.com/ggml-org/llama.cpp. Use as the baseline and integration reference.
- Recent upstream Arm performance discussion: https://github.com/ggml-org/llama.cpp/discussions/30069. Shows how strongly thread count and architecture affect prefill/decode, and why runner-specific measurements matter.

## What the latest MatrixFlow Q4 run actually proved

Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/53086108536  
Commit: `a0e8b067d3d9399e24dc8e996a96c9329697e68e`

Both Ubuntu x86-64 and ARM64 jobs passed, including pinned upstream GGML CPU backend builds and correctness checks.

- Q4_0 × Q8_0 synthetic 524,288-element test: x86 AVX2 0.0681 ms vs scalar 0.2722 ms in the upstream-comparison run (~4.0x); ARM NEON 0.0700 ms vs scalar 0.1278 ms (~1.8x).
- MatrixFlow Q4_K scalar implementation matched the pinned GGML dequantization reference across 524,288 elements.
- The Q4_K timing comparison is **not** a fair optimized-kernel comparison: the reference deliberately dequantizes then accumulates. Do not present its ratio as a GGML speedup.
- These are synthetic microbenchmarks, not model inference results.

The ARM build detected dotprod, i8mm and SVE support, but not SME. The x86 runner built its native AVX2/AVX-512 path; the guest CPU feature report must be treated as runner-specific, not a universal GitHub host specification.

## Large cache and multiple machines: correct interpretation

A runner's cache hierarchy is local to that runner. Multiple GitHub-hosted runners do not create one larger coherent L3 cache, and a cache size reported inside a VM/container may not reveal the full physical host cache. Record `lscpu -C`, sysfs cache topology, CPU model/features, affinity, and measured working-set curves on every job before choosing tile sizes.

For multi-machine inference, network transfer between nodes is not cache access. Splitting every transformer layer or every token across remote runners is likely to lose to network latency and serialization unless the fabric is extremely fast and the workload is large enough. The first high-value distributed design is usually **data-parallel model replicas / independent request or batch shards**, with each worker keeping its own model weights and hot tensors local. Then test more complex tensor/pipeline partitioning only with measured link bandwidth, RTT, activation size, and per-layer compute.

Potential roles for the pool:
1. Per-runner architecture qualification and autotuning (x86 and ARM independently).
2. Independent full-model inference benchmark repetitions and prompt/batch shards.
3. Data-parallel serving replicas, routing requests to the best-fit worker.
4. Specialized draft/verification or expert workers only after measuring transfer overhead.
5. Persistent cache/weight reuse within a long-lived worker session; do not assume GitHub runner cache persists across fresh jobs.

## Next experiments (ordered)

1. Capture real cache topology and working-set throughput on both runner architectures. Choose tile sizes from measurements, not guessed L1/L2/L3 labels.
2. Build pinned upstream llama.cpp and ik_llama.cpp on the same x86 and ARM runners. Benchmark the same Qwen2.5-0.5B-Instruct Q4_K_M artifact with identical pp/tg lengths, thread counts, warmups, repetitions, and CPU affinity.
3. Add an ARM KleidiAI build as a separate variant; log the build option and runtime backend evidence. Compare enabled vs disabled on the same ARM runner.
4. Test long-context decode separately, including KV-cache growth and memory bandwidth.
5. Add mistral.rs only after confirming a genuinely comparable model/quantization route.
6. Evaluate multi-runner data parallelism using independent requests first. Measure aggregate tokens/s, per-request latency, network bytes, and worker utilization. Do not claim single-request acceleration from aggregate throughput.
7. Only integrate upstream code/layouts or add MatrixFlow dispatch when full-model benchmarks show repeatable benefit.

## Benchmark contract

Every result records: repository and exact commit, model URL/revision and SHA-256, quantization, CPU model/features, cache topology, runner image, compiler/build flags, thread count/affinity, context and batch sizes, warmups/repetitions, prefill tokens/s, decode tokens/s at stated context, peak memory, and available hardware counters. If `perf` counters are unavailable in hosted runners, state that explicitly and use wall-time plus hardware metadata; never fabricate cycles/token.

All experiments remain on this feature branch. No changes to `main` or merges without approval.
