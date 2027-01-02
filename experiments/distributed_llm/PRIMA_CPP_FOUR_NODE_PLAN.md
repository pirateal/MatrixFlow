# PRIMA.CPP four-node CPU qualification plan

## Why this engine is a priority

PRIMA.CPP is an independent llama.cpp-derived distributed inference engine
designed for low-resource heterogeneous clusters. Its distinctive mechanisms
are pipelined-ring parallelism, model-weight prefetch, mmap-based loading and
a heterogeneity-aware layer scheduler. Its README documents 4-node operation
and specifically targets single-request inference, including Qwen2.5-32B.

Upstream: https://github.com/OpenCPIL/prima.cpp (MIT license).

## MatrixFlow integration

Use four Ubuntu x86-64 runners initially, then repeat on the mixed x86-64/ARM64
HyperCloud pool if the engine supports the cross-architecture binary protocol.

The existing authenticated MatrixFlow overlay supplies these private node IPs:

- rank 0: 10.239.0.11
- rank 1: 10.239.0.12
- rank 2: 10.239.0.13
- rank 3: 10.239.0.14

PRIMA's ring uses a data port (default 9000) and signal port (default 10000).
Both must be reachable only through the private TUN overlay. Do not expose them
on a public interface. Validate bidirectional rank-to-rank connectivity before
starting inference.

## CPU-only build

Install GCC, make, CMake, fio, git, wget, libzmq3-dev and curl. Build HiGHS
>=1.9 on rank 0 for its workload scheduler, then build PRIMA.CPP without
CUDA. Do not set GGML_CUDA or GPU offload options. Record the exact upstream
commit and build flags on every rank.

## Model and measurements

First qualification model: Qwen2.5-32B-Instruct Q4_K_M GGUF (~19.85 GB).
Each node receives the same verified model file; the scheduler assigns layer
windows and can mmap/prefetch weights. Run 32, 64 and 128 generated-token
trials with a fixed prompt and context. Capture:
- first-token latency and steady-state tokens/second;
- per-rank CPU utilisation, memory pressure, page faults and disk reads;
- ring network bytes, throughput and per-hop latency;
- automatic layer assignment and whether any rank is dropped;
- exact model SHA-256 and output completion.

Run local single-node Qwen2.5-7B and Qwen2.5-14B baselines separately. Compare
distributed 32B capacity and speed against a same-model single-node baseline
only when that baseline can actually load without swapping or OOM. Keep
capacity success separate from single-stream speedup.

## Acceptance criteria

1. Four ranks complete one coherent request and return a complete response.
2. All four ranks participate, or the scheduler's removal of a slower rank is
   explicitly recorded and explained.
3. Report single-stream decode tok/s and time-to-first-token, not aggregate
   replica throughput.
4. Repeat each measured configuration at least three times.
5. No GPU execution, no public worker ports, and no changes to main.
