# Four-Server Qwen3 MoE CPU Inference Experiment

Date: 2027-01-01  
Branch: `matrixflow-hypercloud-distributed-ai-v1`  
Workflow: `.github/workflows/matrixflow-hypercloud-qwen3-moe.yml`

## Objective

Test a materially different model family from the earlier Petals BLOOM runs: Qwen3-30B-A3B, a mixture-of-experts (MoE) model with approximately 30B total parameters and approximately 3B active parameters per token. The target is four Ubuntu x86 runners, each expected to provide roughly four CPU threads and 16 GB RAM. The workflow records actual CPU affinity, cgroup CPU quota, effective cpuset, memory and disk instead of assuming the advertised runner size. Important thread distinction: the client is explicitly set to four threads, but the remote RPC server has its own thread setting. This first pass leaves the server default unchanged; llama.cpp currently defaults that server to half the detected hardware concurrency, so a four-logical-CPU runner is expected to use two RPC CPU threads. The next tuning pass must set `ggml-rpc-server -t 4` on each remote worker.

## Model and quantization

- Repository: `bartowski/Qwen_Qwen3-30B-A3B-GGUF`
- File: `Qwen3-30B-A3B-Q4_K_M.gguf`
- Approximate model file size: 18.63 GB (decimal GB as shown by the model repository).
- Architecture: `qwen3moe`.
- Quantization: Q4_K_M.
- Prompt format: Qwen3 ChatML tokens.
- Generation target: 64 tokens; context 1024; four CPU threads on the client.

The model file is larger than one 16 GB worker's RAM, intentionally exercising remote weight placement. It is downloaded to the controller runner's local disk; the three remote RPC workers expose CPU devices over the MatrixFlow authenticated overlay. The first runner also contributes its own local CPU device, giving four compute nodes in total.

## Topology

- worker-01: controller, first local CPU device, model-file host and benchmark client.
- worker-02: llama.cpp RPC CPU device (default RPC-server thread count in this first pass).
- worker-03: llama.cpp RPC CPU device (default RPC-server thread count in this first pass).
- worker-04: llama.cpp RPC CPU device (default RPC-server thread count in this first pass).

All four nodes join the existing MatrixFlow IPv4 overlay. The llama.cpp RPC endpoints are private overlay addresses, not public listeners. The controller's temporary Cloudflare WebSocket ingress is used only for the existing overlay rendezvous path. RPC traffic stays on the overlay.

## Measurements

The workflow collects:

1. Per-node CPU model, logical CPUs, process affinity, cgroup `cpu.max`, effective cpuset, memory limit and disk.
2. llama.cpp version and the output of `llama-cli --list-devices` with all three RPC endpoints.
3. Model file size and SHA-256.
4. Prompt processing tokens/sec and steady decode tokens/sec from llama.cpp.
5. End-to-end inference wall time and complete client/RPC/controller logs.

A successful run must generate output and expose a parseable decode rate. The logs must also be inspected to verify that all three remote RPC devices actually receive model buffers. TCP reachability or a non-empty RPC device list alone is not proof that model weights were distributed correctly.

## Why MoE

A dense model with 30B parameters would require all 30B weights for every token. Qwen3-30B-A3B activates only a subset of experts per token, reducing active computation while retaining a much larger total parameter pool. This may improve useful model capability per unit of compute, but it does not guarantee faster generation: expert placement, memory bandwidth, RPC transfer, CPU threading and network latency remain decisive.

## Comparison context

Previously verified Petals WAN CPU results were approximately 1.1 tokens/sec for BLOOM-560M across four workers and 1.29 tokens/sec decode for BLOOM-1.1B across two workers. Those are not directly comparable to llama.cpp RPC because the model, runtime, transport, quantization and benchmark setup differ. The new run is a separate backend experiment, not a claim that MoE or RPC is already faster.

The existing four-worker Gemma 3 1B Q4_K_M llama.cpp RPC workflow provides a smaller-model reference. A controlled apples-to-apples comparison should repeat both models on the same runner class, with the same prompt length, output length, thread count and overlay topology.

## Current run

- Run ID: 53132200968
- URL: https://github.com/pirateal/MatrixFlow/actions/runs/53132200968
- Status at last check: in progress; all four runners had completed hardware inventory and were compiling llama.cpp.
- No speed result is claimed until the run finishes and the uploaded artifacts have been inspected.

## Safety and lifecycle

- Workflow job timeout: 90 minutes.
- Worker processes have a bounded 70-minute overlay lifetime.
- RPC ports bind to private overlay addresses only.
- No model or workflow changes are made on `main`; no merge is performed.
\n\n## Thread-tuning follow-up\n\nThe official llama.cpp RPC server implementation exposes `-t/--threads`; the first pass intentionally records the default rather than assuming the client `--threads 4` setting propagates to remote workers. A follow-up run should explicitly use `ggml-rpc-server -t 4`, then compare identical model, prompt, output-token count and runner class. This separates a client-thread setting from the actual remote CPU worker setting.\n