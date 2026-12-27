# Validation Status Register

Status is intentionally conservative. "Passed" means the referenced experiment completed its defined acceptance checks; it does not imply production readiness or performance superiority.

## Demonstrated

| Capability | Evidence | Interpretation |
|---|---|---|
| Runner hardware discovery | MHRF 144-candidate run [52070817498](https://github.com/pirateal/MatrixFlow/actions/runs/52070817498) | Candidate guest-visible hardware profiles collected; not physical-host topology. |
| Four-host FP4/INT4 shard execution | [52057593935](https://github.com/pirateal/MatrixFlow/actions/runs/52057593935) | Four distinct runner machines computed shards and coordinator verified exact reconstruction. |
| Sixteen-worker FP4 stress | [51957512166](https://github.com/pirateal/MatrixFlow/actions/runs/51957512166) | 1,048,576 FP4 nodes processed and checked; not a scaling speedup result. |
| Eight-peer all-to-all messaging | [51958187875](https://github.com/pirateal/MatrixFlow/actions/runs/51958187875) | 56 directed messages and 56 acknowledgements through a hub. |
| Sustained eight-peer traffic | [51958375469](https://github.com/pirateal/MatrixFlow/actions/runs/51958375469) | 1,792 directed messages and 1,792 acknowledgements over persistent sessions. |
| Reconnect and task recovery | [51958554735](https://github.com/pirateal/MatrixFlow/actions/runs/51958554735) | A worker resumed after a forced disconnect using an application checkpoint. |
| Open Distributed Computer | [51979249679](https://github.com/pirateal/MatrixFlow/actions/runs/51979249679) | Three runner jobs, 12 slots, 48 FP4 tasks verified and remote object service exercised. |
| Four-peer Petals inference | [52086956293](https://github.com/pirateal/MatrixFlow/actions/runs/52086956293) | 24/24 remote blocks covered and eight tokens generated. |
| Two-peer Petals inference | [52077187339](https://github.com/pirateal/MatrixFlow/actions/runs/52077187339) | CPU peer model execution and inference path completed. |
| Binary relay | [52080580693](https://github.com/pirateal/MatrixFlow/actions/runs/52080580693) | x86-64/ARM64 bidirectional payload exchange with SHA-256 verification. |
| Persistent concurrent relay | [52081517076](https://github.com/pirateal/MatrixFlow/actions/runs/52081517076) | Verified 64 MiB each direction at concurrency 1, 2, 4 and 8. |
| Latest TCP protocol tests | [52101489359](https://github.com/pirateal/MatrixFlow/actions/runs/52101489359) | Framing, integrity and FP4 packing tests passed. |
| Latest VIC integration | [52101489363](https://github.com/pirateal/MatrixFlow/actions/runs/52101489363) | Native backend build, local circuit graph, CUDA RPC protocol compile and multi-tile tests passed. |
| Remote media CPU baseline | [52097245457](https://github.com/pirateal/MatrixFlow/actions/runs/52097245457) | CPU FFmpeg baseline workflow completed. |
| Cross-runner media handoff | [52098182833](https://github.com/pirateal/MatrixFlow/actions/runs/52098182833) | Artifact-mediated media transfer and decode completed. |

## Not demonstrated / still experimental

| Capability | Current evidence |
|---|---|
| Direct public inbound TCP between hosted runners | A public-address probe timed out. |
| Direct private TCP between the selected MHRF runners | Client logs timed out; a green diagnostic workflow is not a TCP pass. |
| End-to-end RDMA WRITE between hosted runners | Local MANA/ConnectX provider readiness was observed in candidate allocations, but the private peer path failed. No RDMA bandwidth result. |
| Cloudflare Durable Object WebSocket fabric | Deployment and live runner validation remain pending. |
| Faster distributed inference | Successful generation exists, but comparable single-worker versus multi-worker benchmarks are still required. |
| Production ODC security and persistent storage | Experimental prototype; requires TLS, stronger identity, durable/replicated storage and operational controls. |
| MatrixFlow-native video codec | Research direction only; conventional H.264/HEVC remains the baseline. |
| Artifact mailbox reliability | Recent workflow attempts failed; debug before using as a dependable channel. |
| Adaptive independent uplink/downlink control | Code and unit tests exist; a rigorous sustained live directional benchmark is still required. |

## Benchmark rules

Every claimed improvement must include:
1. The same workload and output validation on all alternatives.
2. Repeated runs and a summary of variance.
3. Both per-direction and aggregate network measurements.
4. Separate connection, transfer, compute and aggregation times.
5. Worker CPU/memory use and queue/backpressure information.
6. A serial CPU baseline and a conventional transport/runtime baseline.

Correctness, connectivity, throughput and useful system-level speedup are four separate acceptance gates.


## Four-runner GitHub-native all-to-all additions — 27 December 2026

The project now also includes the latest four-worker artifact exchange implementation from MatrixFlow main:

- `.github/workflows/matrixflow-four-cpu-all-to-all.yml` with `experiments/github_native_fabric/four_worker_all_to_all.py` and `docs/MATRIXFLOW_FOUR_CPU_ALL_TO_ALL.md`.
- `.github/workflows/matrixflow-github-native-four-runner.yml` with `experiments/github_native_fabric/four_runner_all_to_all.py` and `docs/MATRIXFLOW_GITHUB_NATIVE_FOUR_RUNNER_FABRIC.md`.

These designs target four independent CPU workers and 12 directed peer edges using GitHub Actions Artifacts as asynchronous store-and-forward. The intended acceptance condition is that each worker verifies three incoming peer payloads and receives three acknowledgements for its outgoing payload.

**Current status: not passed.** The latest observed runs for the four-runner workflow (52102597269 and 52102608141, 27 December 2026) concluded failure and returned no workflow jobs in the run-jobs endpoint. No successful four-runner all-to-all result is recorded yet. The two-runner GitHub-native exchange remains the separate passed control ([52101879486](https://github.com/pirateal/MatrixFlow/actions/runs/52101879486)). Diagnose the jobless workflow failure before claiming the four-worker extension works.


## CPU-runner Ollama browser chat — 27 December 2026

The project now includes `runner-chat/server.py`, `runner-chat/index.html`, `runner-chat/README.md` and `.github/workflows/matrixflow-ollama-chat.yml`. The intended service runs Ollama on an Ubuntu CPU runner, preloads a selected model (default `llama3.2:3b`), streams responses to an authenticated browser UI, and exposes the UI through a Cloudflare Tunnel. No GPU is required.

**Current status: not deployed.** Latest run [52103121263](https://github.com/pirateal/MatrixFlow/actions/runs/52103121263) failed at `Validate required secrets`; Ollama installation, model pull, web server and tunnel steps were skipped. The workflow requires repository secrets `CLOUDFLARE_TUNNEL_TOKEN` and `CHAT_ACCESS_PASSWORD`. The previous attempt [52103062061](https://github.com/pirateal/MatrixFlow/actions/runs/52103062061) also failed. Add the secrets only in the destination repository's Actions secrets; never commit them or put them in workflow inputs.
