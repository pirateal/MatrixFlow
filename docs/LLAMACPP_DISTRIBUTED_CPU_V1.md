# MatrixFlow llama.cpp Four-Runner Distributed CPU Inference v1

**Status:** 1B four-runner inference validated; this branch now tests Qwen2.5-32B Q4 capacity across the same four 4-thread CPU RPC workers.
**Purpose:** prove that one GGUF model can load and generate through four independent CPU-backed GGML RPC devices over MatrixFlow's authenticated Chisel transport.

## Design

This experiment deliberately keeps the already-passing [secure RPC bridge](SECURE_RPC_BRIDGE.md) intact. It adds a new workflow so inference failures cannot break the established transport test.

All four runner jobs build the same pinned llama.cpp revision with `GGML_RPC=ON`. Each runs one loopback-only `ggml-rpc-server` process configured for four worker threads:

| Runner | Local RPC service | Remote endpoint visible to coordinator | CPU threads |
|---|---|---|---:|
| 0 | `127.0.0.1:50052` | `127.0.0.1:50052` | 4 |
| 1 | `127.0.0.1:50052` | `127.0.0.1:51001` | 4 |
| 2 | `127.0.0.1:50052` | `127.0.0.1:51002` | 4 |
| 3 | `127.0.0.1:50052` | `127.0.0.1:51003` | 4 |

Runner 0 also runs the llama.cpp client and the rendezvous services. Its client is set to one CPU thread so it does not compete excessively with its four-thread RPC CPU backend. The four RPC devices are selected with an explicit equal tensor split.

The planned resource target is 4 runners × 4 threads and approximately 64 GB aggregate RAM. The workflow records the actual visible CPU quotas, memory limits and root-disk capacity on every job; the run report must use those measured values rather than assuming the plan was granted.

## Pinned software and model

- llama.cpp commit: `3c13a6e30951f860e91391cc898ed1407daa3c73`
- Build: CPU backend plus `GGML_RPC=ON`; `llama-cli` and `ggml-rpc-server`
- RPC worker threads: 4 per runner
- Test model: `ggml-org/gemma-3-1b-it-GGUF`
- Model revision: `f9c28bc`
- GGUF: `gemma-3-1b-it-Q4_K_M.gguf` (approximately 806 MB)
- Inference: greedy decode, bounded context, up to 64 generated tokens by default

The model is downloaded only on Runner 0. Every worker exposes a CPU device through RPC; model weights and the KV cache are allocated across the four RPC devices.

## Verified run 2 — 2026-12-27

Run: [52109137305](https://github.com/pirateal/MatrixFlow/actions/runs/52109137305) — workflow conclusion **success**, with all four runner jobs successful.

### Measured hardware

| Runner | CPU reported by guest OS | Visible CPUs | Guest-visible RAM |
|---|---|---:|---:|
| 0 | Intel Xeon 6975P-C | 4 | 15.33 GiB |
| 1 | AMD EPYC 9V74 80-Core Processor | 4 | 15.61 GiB |
| 2 | AMD EPYC 7763 64-Core Processor | 4 | 15.61 GiB |
| 3 | Intel Xeon 6975P-C | 4 | 15.33 GiB |

Aggregate guest-visible allocation: **16 vCPUs and 61.89 GiB RAM**. The inventory did not expose cgroup CPU or memory limits in this run, so these figures are the OS-visible guest resources, not claims about physical host capacity.

### Model and correctness evidence

- Model: `ggml-org/gemma-3-1b-it-GGUF`, revision `f9c28bc`, file `gemma-3-1b-it-Q4_K_M.gguf`.
- File size: 806,058,240 bytes.
- SHA-256: `8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135`.
- All four RPC endpoints were seen by the coordinator: `127.0.0.1:50052`, `:51001`, `:51002`, and `:51003`.
- Each runner's proof file recorded **10 GRAPH_COMPUTE commands** (40 total). Each server was confirmed started and loopback-only.
- The distributed generation completed with 24 generated tokens. Coordinator status was `PASS`.

### Initial performance result

| Measurement | Single-runner CPU baseline | Four-runner RPC |
|---|---:|---:|
| Client/server threads | 4 local CPU threads | 1 coordinator client thread + 4 threads on each RPC server |
| Prompt throughput | 75.1 tokens/s | 2.19 tokens/s |
| Decode throughput | 22.1 tokens/s | 5.58 tokens/s |
| Process wall time | 2.042 s | 54.559 s |

The first distributed run therefore demonstrated **correct multi-host model execution, not acceleration**. Decode was about 4.0× slower than the local baseline; prompt processing was about 34× slower. The distributed wall time includes model loading and inference after the model was downloaded. These results are a first correctness/latency baseline, not a tuned benchmark.

A follow-up run repeated the 24-token test after the metrics parser was fixed: local baseline 100.3 prompt tokens/s and 37.4 decode tokens/s; distributed RPC 2.35 prompt tokens/s and 5.45 decode tokens/s. The model response is now also copied into the coordinator `status.json`, and the default test length has been increased to 64 tokens.

The original baseline JSON had null throughput fields because llama-cli printed its baseline rates in an interactive summary (`Prompt: … t/s | Generation: … t/s`) rather than the detailed `prompt eval time` / `eval time` lines. The parser now accepts both formats, so the next run will store those baseline rates directly in `status.json`.

## Large-model capacity trial — Qwen2.5 32B Instruct Q4_K_M

This is the active capacity test on the same four 4-thread CPU RPC workers. The earlier 70B target was replaced with a smaller 32B first capacity trial; this model is still larger than the RAM of one runner.


### Runner scheduling and startup reliability

A prior attempt exposed a coordinator/worker startup race: a remote worker could be scheduled before Runner 0, then wait only six minutes for Runner 0 to publish the bootstrap artifact. In the observed run, Runner 1 built llama.cpp and started its RPC server successfully, but failed after the six-minute bootstrap poll expired while Runner 0 remained queued. This was a workflow timeout, not a model-load failure.

The workflow now:
- Allows up to 60 minutes for remote workers to receive Runner 0's bootstrap artifact.
- Has Runner 0 poll for all three encrypted worker credentials concurrently, for up to 60 minutes total rather than six minutes per worker sequentially.
- Allows up to 60 minutes for workers to receive the pinned Chisel host-key fingerprint.
- Allows workers to wait up to 75 minutes for the coordinator's final inference status.
- Sets the overall runner-job timeout to 180 minutes so queue delay does not immediately consume the whole execution window.
- Emits periodic wait messages so the Actions log shows which handoff is pending.

The large-model downloader now resumes an interrupted partial file where the server supports HTTP range requests and prints a 15-second download heartbeat with bytes received, throughput and elapsed time. This makes a large download visibly active in the Actions log instead of appearing stalled while subprocess output is buffered.

These changes improve resilience and observability; they do not increase GitHub's runner allocation priority or guarantee a faster external download.

### Measured runner resources

The previous successful four-runner inventory measured:

- 4 OS-visible CPUs per runner.
- 16.76 GB decimal RAM per runner (about 15.61 GiB).
- 67.04 GB decimal aggregate RAM (about 62.44 GiB).
- About 91.1 GB decimal free root disk per runner at inventory time.

These are guest-visible measurements. The cgroup memory limit was not reported, so the new workflow samples process RSS, process high-water RSS, MemAvailable and cgroup memory.current during inference, and checks actual memory/disk preflight on every run.

### Selected model and allocation

- Model: `bartowski/Qwen2.5-32B-Instruct-GGUF`
- File: `Qwen2.5-32B-Instruct-Q4_K_M.gguf`
- Listed file size: approximately 19.85 GB (decimal), from the model repository's quantization table.
- Quantization: Q4_K_M, approximately 32 billion parameters.
- Context: 512 tokens for the first capacity test.
- Generation: 64 tokens by default.
- Model file downloads only on Runner 0; llama.cpp places tensors across the four RPC devices.
- Device split: `--tensor-split 1,1,1,1`.
- Each RPC server: 4 CPU threads; 16 configured distributed worker threads total.
- Single-runner baseline: intentionally skipped because the complete 19.85 GB file is larger than one runner's measured 16.76 GB RAM.

At an ideal equal split, 19.85 GB of weights is about 4.96 GB (4.62 GiB) per runner. Against the measured 15.61 GiB of guest-visible RAM, that leaves about 10.99 GiB per runner before KV cache, compute buffers, runtime overhead and the operating system. The estimate is only a planning figure: actual tensor and KV allocations can differ, which is why each runner records memory telemetry.

The workflow requires at least 4 GiB of estimated headroom after the model-share estimate. It requires at least 40 GiB of free root disk on Runner 0 for model download/build/output staging and 15 GiB on each remote worker.

A 60 GB model would need approximately 15 GB (13.97 GiB) of weights per runner under an equal split, leaving only about 1.64 GiB of the measured 15.61 GiB before runtime and operating-system overhead. That is not a safe next step. Establish the 32B distributed load first, then increase model size or quantization in measured increments.

The model repository reports Q4_K_M at approximately 19.85 GB and provides the exact filename used by this workflow. The run records the actual downloaded byte count and SHA-256 so the test result is tied to the exact model file used.

### Acceptance criteria

1. All four runner inventories pass memory-headroom and disk-space preflight.
2. All four RPC servers start with 4 threads each.
3. Three authenticated Chisel reverse tunnels connect.
4. The model downloads and its actual byte size and SHA-256 are recorded.
5. All four RPC devices are registered with an equal split.
6. Generation completes and generation output is retained in the coordinator inference log.
7. Each node records at least one `GRAPH_COMPUTE` command.
8. Each node's memory trace records RSS high-water and available memory.
9. Report model download time, prompt throughput, decode throughput, generated-token count, model load/total wall time and peak observed memory on every node.

The goal is to prove that a model larger than one runner's RAM can be loaded and executed across the four CPU RPC devices. This test does not assume that geographically separated CPU workers will be faster than one local machine.

## Test sequence

1. Collect hardware inventory from all four runners.
2. Build the same pinned llama.cpp revision on each runner.
3. Start each RPC server on loopback only, with four threads and local RPC tensor cache.
4. Start Chisel on Runner 0; each remote runner connects outward through an authenticated, host-key-pinned reverse tunnel.
5. Confirm the three remote reverse listeners and Runner 0's local RPC endpoint.
6. Download the selected 32B model on Runner 0, record its byte size and SHA-256, and skip the single-runner baseline because the model file exceeds one runner's measured RAM.
7. Run the same model through four RPC devices with `-ngl 99`, one client thread and `--tensor-split 1,1,1,1`.
8. Save full logs, model hash, hardware inventories, prompt/decode timing, wall time and the observed RPC endpoints.
9. Each RPC server log must contain a `GRAPH_COMPUTE` command. This worker-side evidence is the gate for claiming that the device performed graph computation.

## Measurements and decision rules

Record separately:
- actual vCPU quota and memory limit of each runner;
- llama.cpp commit and model SHA-256;
- model download time and size;
- local baseline prompt processing and decode tokens/s;
- four-runner distributed prompt processing and decode tokens/s;
- total inference wall time;
- whether all four RPC endpoints were registered;
- whether all four RPC server logs contain graph-compute commands.

**A process that merely connects to all four RPC endpoints is not a distributed-inference pass.** The run only qualifies as distributed execution when the coordinator's inference completes and every one of the four RPC server logs records graph computation. A speedup claim additionally requires comparing like-for-like baseline and distributed decode metrics.

The first run is a correctness and allocation test, not an assumption that four geographically separated CPU runners will be faster. Network latency may make single-stream generation slower.

## Security boundary

- The `ggml-rpc-server` listener binds to `127.0.0.1:50052` on every runner.
- Only the Chisel rendezvous endpoint is reachable through Cloudflare HTTPS/WebSocket.
- Workers authenticate with one-run random passwords encrypted to Runner 0's ephemeral RSA public key.
- Workers pin the Chisel server fingerprint.
- The RPC ports are never directly exposed on a public interface.
- The runner jobs are disposable; no model input or sensitive data should be sent through this experimental service.

Upstream llama.cpp describes RPC as proof-of-concept, fragile and insecure. This workflow keeps it behind the authenticated bridge and is limited to non-sensitive test prompts.

## Run and artifacts

Workflow: [MatrixFlow llama.cpp Four-Runner RPC Inference](../.github/workflows/matrixflow-llamacpp-rpc.yml)

Expected artifacts:
- `mf-llama-rpc-coordinator`: local baseline, distributed inference logs, status and metrics JSON, model hash and Runner 0 inventory.
- `mf-llama-rpc-worker-1`, `-2`, `-3`: RPC server logs, worker graph-compute evidence and hardware inventory.

## Completion criteria

- Four runner jobs build the pinned commit.
- Four loopback RPC servers start with four worker threads each.
- Three authenticated Chisel reverse tunnels connect to Runner 0.
- Runner 0 downloads the model and records its byte size and SHA-256; the single-runner baseline is skipped by design.
- The four-device RPC generation completes with the same model.
- All four RPC devices appear in the coordinator logs.
- All four RPC server logs show at least one `GRAPH_COMPUTE` command.

Only after these pass should MatrixFlow add a custom scheduler, alternative transport, or FP4/lattice activation representation.
