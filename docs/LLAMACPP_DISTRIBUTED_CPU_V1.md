# MatrixFlow llama.cpp Four-Runner Distributed CPU Inference v1

**Status:** implementation staged on `matrixflow-llamacpp-rpc-v1`; four-runner validation will be recorded from the first workflow execution.  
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
- Inference: greedy decode, bounded context, 24 generated tokens by default

The model is downloaded only on Runner 0. Every worker exposes a CPU device through RPC; model weights and the KV cache are allocated across the four RPC devices.

## Test sequence

1. Collect hardware inventory from all four runners.
2. Build the same pinned llama.cpp revision on each runner.
3. Start each RPC server on loopback only, with four threads and local RPC tensor cache.
4. Start Chisel on Runner 0; each remote runner connects outward through an authenticated, host-key-pinned reverse tunnel.
5. Confirm the three remote reverse listeners and Runner 0's local RPC endpoint.
6. Download the model and run a one-runner, four-thread CPU baseline on Runner 0.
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
- The local baseline completes.
- The four-device RPC generation completes with the same model.
- All four RPC devices appear in the coordinator logs.
- All four RPC server logs show at least one `GRAPH_COMPUTE` command.

Only after these pass should MatrixFlow add a custom scheduler, alternative transport, or FP4/lattice activation representation.
