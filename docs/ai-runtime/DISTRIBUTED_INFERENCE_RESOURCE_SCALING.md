# MatrixFlow Distributed Inference and Resource Scaling

**Branch:** `matrixflow-ai-compute-worker-v1`  
**Status:** experiment plan; no distributed-inference performance claim yet  
**Baseline qualification:** eight-worker authenticated AI pool passed on 31 December 2026  
**Main:** unchanged

## Objective

Turn the existing MatrixFlow hardware pool into a shared inference resource that can:

1. Load models whose weights do not fit comfortably in one worker's RAM.
2. Determine whether splitting model execution across CPUs improves single-stream token generation speed.
3. Increase aggregate request throughput by running independent sequences concurrently.
4. Preserve authenticated worker admission, routing, leases, health checks and failover.

Capacity scaling, single-request latency/speed, and aggregate throughput are separate outcomes. A larger aggregate RAM figure is not a shared address space, and adding workers does not automatically increase tokens/second.

## Existing MatrixFlow work to reuse

- The eight-worker AI pool and its pinned-TLS authenticated reverse-link/MuxTunnel control fabric.
- The SQLite-backed hardware-pool registry, leases, heartbeats, task recovery and controller lifecycle.
- The current worker inventory, including architecture, logical CPUs, guest-visible memory, CPU cache and native FP4 availability.
- `experiments/distributed_llm/run_inference.py` and the earlier four-runner llama.cpp RPC experiment as a benchmark starting point.
- The existing Qwen3 0.6B eight-worker qualification as the control-plane and model-execution smoke baseline.

Do not create a second worker registry, rendezvous service or unauthenticated public RPC listener. The earlier four-runner RPC workflow used a separate TUN overlay; it is useful as prior experimental code, but the new integration should carry RPC traffic over the already-qualified MatrixFlow fabric rather than revive a parallel network.

## Prior performance warning

A previous four-runner llama.cpp RPC comparison recorded approximately 37.4 generated tokens/s locally versus 5.45 tokens/s when distributed for a small Gemma 3 1B test. Treat this as a warning about network and RPC overhead, not a universal result: the exact model, build, placement, transport and workload matter.

This makes a measured local baseline mandatory before adding remote devices.

## Candidate execution designs

### A. Model capacity / weight sharding

Use a llama.cpp CPU RPC backend as the first candidate. A coordinator discovers remote CPU devices and places model tensors across local and remote memory. The RPC project documentation explicitly labels the backend proof-of-concept and insecure on an open network; therefore RPC endpoints must remain private to disposable workers and reachable only through authenticated MatrixFlow transport.

This design primarily tests whether a larger model can be loaded. It may reduce or increase generation speed; do not assume speedup.

### B. Pipeline parallelism

Assign contiguous model-layer ranges to workers and pass activations between stages. This is a separate design from merely splitting weights across RPC devices. Measure per-token stage latency and synchronization overhead. Pipeline parallelism is particularly interesting for throughput with multiple concurrent sequences; it does not guarantee lower latency for one sequence.

### C. Request/data parallelism

Keep a complete model replica on each capable worker and route independent requests to separate workers. This does not make one request faster, but it can increase aggregate requests/second and keep network traffic out of the token-generation loop. This should remain the throughput control experiment.

### D. Hybrid MatrixFlow execution

After a stable CPU baseline, profile selected quantized operations and determine whether native MatrixFlow FP4 logic can accelerate a useful part of the inference pipeline. Do not replace established GGUF matrix kernels without end-to-end measurements. Record exactness, conversion overhead, cache behaviour and speed separately.

## Pool profiles

1. **Single-worker control:** one x86-64 worker runs the whole model locally.
2. **Homogeneous scale-out:** 1, 2, then 4 x86-64 workers; keep the four ARM64 workers warm standby.
3. **Heterogeneous capacity test:** add ARM64 workers as RPC devices only after homogeneous results are captured.
4. **Eight-worker inference profile:** allow all eight workers to be active for a dedicated inference experiment; keep failover qualification as a separate run/profile. Do not silently change the existing 4-active/4-standby qualification policy.

Use the actual inventory reported by each runner. Never assume that all hosted runners expose identical RAM, cache, CPU frequency or sustained capacity.

## Model progression

- Keep Qwen3 0.6B as the known-good smoke/control model.
- Benchmark a 4B-class instruct model in a documented GGUF quantization first (Q4_K_M is the initial comparison point).
- If memory and correctness gates pass, repeat with an 8B-class model.
- Consider 14B/32B only after actual aggregate memory, disk capacity, model download, tensor placement and sustained runtime are established.

Pin model repository, exact GGUF filename, revision/digest, llama.cpp commit, compiler flags, context length, batch sizes, thread counts and quantization. All participating workers must load compatible builds and the same model revision.

## Network integration requirement

The current hardware-pool MuxTunnel is the trusted control and transport foundation. Before enabling llama.cpp RPC:

- Design an explicit, bounded RPC data-stream type and worker registration metadata.
- Bind RPC server sockets to loopback/private interfaces only.
- Carry the RPC byte stream through authenticated, encrypted MatrixFlow routes; never publish port 50052 or another RPC port to the Internet.
- Add per-worker byte, connection, idle-time and lifetime limits.
- Preserve backpressure; do not buffer an entire model tensor or unbounded RPC stream in Python memory.
- Verify route identity and worker role before allowing a coordinator to open a data stream.
- Keep control messages separate from bulk tensor traffic so model transfers cannot starve heartbeats and leases.
- Measure transport throughput, RTT, retransmits, CPU cost and bytes transferred independently of model inference.

The RPC implementation is explicitly experimental/insecure upstream. MatrixFlow's authenticated tunnel reduces network exposure but does not make an untrusted RPC implementation safe for sensitive workloads. Use disposable test workers and test models only.

## Benchmark protocol

For each model and worker count, run at least three repetitions after a warm-up:

1. Local single-worker baseline.
2. Distributed execution with the same model, prompt, context, output length and llama.cpp build.
3. Request-parallel baseline using the same number of independent local model replicas where memory permits.

Record:

- Model identity, quantization, digest, llama.cpp commit and build options.
- Worker architecture, CPU model, logical CPUs, cache topology, guest-visible RAM and free disk.
- Model load time and confirmed tensor/device placement.
- Prompt-processing tokens/s and time-to-first-token.
- Generation tokens/s and inter-token latency (median and p95).
- End-to-end wall time, output token count and output correctness.
- Per-worker peak RSS, CPU utilisation and memory pressure.
- RPC/network bytes, throughput, RTT and CPU cost.
- Worker loss behaviour and recovery time.

Do not compare short verifier-token tests with long-form generation. Use a fixed prompt set and enough output tokens to amortize startup; report prompt processing and token generation separately.

## Decision gates

- **Gate 1 — Baselines:** reproduce the Qwen3 0.6B control and establish 4B single-worker performance on x86-64.
- **Gate 2 — Capacity:** demonstrate that a model too large for one worker can be loaded across 2 or 4 workers, with logs proving remote device placement and correct output.
- **Gate 3 — Speed:** show a repeatable single-stream generation speed improvement over the same single-worker baseline. If not faster, record capacity-only success and stop calling it a token-speed improvement.
- **Gate 4 — Throughput:** show whether independent requests across replicas increase aggregate tokens/s and requests/s.
- **Gate 5 — Heterogeneous scale:** test ARM64 participation only after x86 results, then compare mixed versus homogeneous placement.
- **Gate 6 — MatrixFlow acceleration:** profile and benchmark FP4/low-bit operation integration separately from network sharding.

A benchmark run is a pass only when output correctness, model placement and repeatability are verified. A successful process exit alone is insufficient.

## Upstream reference

- llama.cpp RPC backend documentation: https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md
- Existing MatrixFlow distributed CPU/RPC pilot: `experiments/distributed_llm/`
- Existing authenticated pool: `experiments/hardware_pool/` and `.github/workflows/matrixflow-ai-compute-pool.yml`

## Current conclusion

The existing eight-worker pool proves authenticated CPU worker admission, local model inference, native FP4 execution and cross-architecture failover. It does not yet prove model sharding, shared-memory semantics, distributed inference speedup or larger-model execution across the current MuxTunnel fabric.

The next implementation task is a bounded RPC data plane over the existing authenticated MatrixFlow transport, followed by controlled 1/2/4-worker x86 benchmarks and then mixed x86/ARM capacity tests.
