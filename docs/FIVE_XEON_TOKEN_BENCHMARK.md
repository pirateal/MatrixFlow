# MatrixFlow Five Xeon 6975P-C Distributed Token Benchmark

**Workflow:** [MatrixFlow Five Xeon 6975P-C Qwen32B Token Benchmark](../.github/workflows/matrixflow-five-xeon-token.yml)  
**Branch:** `matrixflow-five-xeon-token-v1`  
**Target model:** Qwen2.5-32B-Instruct Q4_K_M  
**Target cohort:** five distinct Intel Xeon 6975P-C candidate VMs, each exposing exactly 480 MiB of guest-visible L3 cache, at least four logical CPUs, at least 14 GiB usable RAM, and at least 10 GiB free root disk.

## Purpose

Acquire five high-cache CPU runner VMs, retain those exact allocations during a single distributed inference run, and measure generation throughput. This is a capacity and execution test, not a prior assumption that distributed inference will be faster than local inference.

## Acquisition method

The workflow launches up to 100 candidate jobs in batches of up to 20. Each candidate inspects:

- Exact CPU model string containing Intel Xeon 6975P-C.
- Sum of unique guest-visible L3 cache groups equal to exactly 480 MiB.
- At least four OS-visible logical CPUs.
- At least 14 GiB usable memory, after applying a visible cgroup memory limit when one is exposed.
- At least 10 GiB free root disk.

Non-matching candidates exit immediately. Matching candidates publish a hardware report and remain allocated while the coordinator selects five distinct GitHub Actions runner IDs. Candidates not selected release their allocation. Selected candidates remain active as the five RPC servers until the benchmark result is published and each has uploaded graph-compute proof.

**Important:** the CPU and cache checks are guest-visible VM measurements. They do not prove exclusive access to a physical host or physically independent cache silicon.

## Why a separate coordinator and builder exist

The five selected Xeon machines are all compute nodes and all receive model work through llama.cpp RPC. One temporary builder compiles llama.cpp once and packages the two binaries plus their shared libraries and the pinned Chisel binary. One temporary coordinator selects the five nodes, manages the authenticated transport, downloads the model, launches inference, and verifies the reports. These two temporary jobs are control-plane jobs; they are not counted among the five compute workers.

This design avoids recompiling llama.cpp independently on every acquired CPU and avoids downloading the model five times.

## Model and inference plan

- Repository: `bartowski/Qwen2.5-32B-Instruct-GGUF`
- File: `Qwen2.5-32B-Instruct-Q4_K_M.gguf`
- Expected file size: approximately 19.85 GB decimal; the run checks the actual file size and records SHA-256.
- Context: 512 tokens for the first test.
- Generated output: 64 tokens by default (manually configurable).
- Five RPC endpoints, equal split: `--tensor-split 1,1,1,1,1`.
- Each worker RPC server: four threads.
- Total configured worker threads: 20.
- Coordinator llama-cli orchestration thread: one.
- CPU-only backend; no GPU assumed.

The model is downloaded once to the coordinator's disk and llama.cpp places model tensors across the five RPC devices. The single-worker baseline is deliberately skipped because the full model file exceeds the RAM target of one candidate.

## Transport and retention

Each candidate RPC server listens only on `127.0.0.1:50052`. Candidate workers connect outward to the coordinator through authenticated Chisel reverse tunnels carried over a Cloudflare Quick Tunnel. Each worker receives a unique random password encrypted with the coordinator's ephemeral RSA public key. The coordinator pins the Chisel server fingerprint. No RPC listener is bound to a public interface.

Qualified candidates stay alive while selection, connection, model download, inference, and graph-compute proof collection proceed. Overall candidate/coordinator job timeouts are bounded at 330 minutes. GitHub runner allocation is still an external scheduling dependency and cannot be accelerated by the workflow.

## Evidence and acceptance criteria

A complete pass requires:

1. Five distinct candidate jobs report exact CPU model and 480 MiB L3 matches.
2. Five distinct GitHub runner IDs are selected.
3. Each selected runner reports at least four logical CPUs, at least 14 GiB usable RAM, and at least 10 GiB free root disk.
4. Five RPC servers start with four threads each.
5. Five authenticated reverse tunnels connect and five local RPC endpoints become reachable.
6. The Qwen2.5-32B GGUF file downloads, meets the minimum size check, and its SHA-256 is recorded.
7. llama.cpp completes generation through five RPC devices and records prompt/decode metrics and generated-token count.
8. Each of the five worker RPC logs contains at least one `GRAPH_COMPUTE` command.
9. The final report records five passing worker proofs and five distinct runner IDs.

A successful model download, five connected endpoints, or an overall green job is not by itself proof of distributed inference. Token generation and per-node graph-compute evidence are mandatory.

## Expected outputs

- `mf-five-token-benchmark-results`: model hash, timings, generated token count, selected hardware reports and verification summary.
- `mf-five-token-proof-<candidate>`: that selected runner's graph-compute proof, server log, and hardware report.
- `mf-five-token-completion`: coordinator status shared with the five retained workers during the run.

## Interpretation

The first objective is to make one 32B model execute correctly across five real candidate allocations. The speed test will then show whether the 20 configured CPU worker threads help. WAN/RPC latency may make generation slower than local inference, even when all five hosts participate correctly.
