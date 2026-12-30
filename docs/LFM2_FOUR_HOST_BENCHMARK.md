# MatrixFlow LFM2 Four-Host Benchmark

Branch: `matrixflow-lfm2-four-host-benchmark-v1`

This experiment measures three different execution layouts on four Ubuntu 24.04 GitHub-hosted CPU runners. It does not assume that four hosts form one shared RAM pool.

## Model

- Family: Liquid AI LFM2-24B-A2B MoE
- Architecture: 24B total parameters, approximately 2B active per token
- Single-host and replica model: `LFM2-24B-A2B-Q4_K_M.gguf` (approximately 14.4 GB)
- Distributed capacity model: `LFM2-24B-A2B-Q8_0.gguf` (approximately 25.4 GB)
- Source: https://huggingface.co/LiquidAI/LFM2-24B-A2B-GGUF
- Inference engine: pinned llama.cpp CPU + RPC build

## Test A — single-host baseline

Runner 0 loads one complete Q4_K_M model and generates the benchmark response. This provides the one-host reference speed.

## Test B — four independent replicas

Each runner loads its own complete Q4_K_M copy and generates the same prompt concurrently. The four per-runner rates can be summed to estimate aggregate throughput for four independent requests. This is request-level parallelism, not a claim that one answer is four times faster.

## Test C — one distributed model

Runner 0 loads the larger Q8_0 model through four llama.cpp RPC devices. The model weights are distributed across the four hosts using equal tensor-split weights. The run records whether all four RPC workers actually execute graph work.

This is primarily a capacity test. It uses Q8_0 while tests A and B use Q4_K_M, so its token rate is not a strict apples-to-apples speed comparison. A follow-up can run Q4_K_M distributed as a matched-speed comparison after the transport is qualified.

## Measurements

Each status JSON records model SHA-256 and byte size, model load time, prompt/completion token counts, prompt tokens/sec, server decode tokens/sec (when the server reports it), and end-to-end effective completion tokens/sec. Hardware inventory and RPC memory samples are retained as artifacts.

## Secure transport

RPC listeners remain bound to loopback. Worker RPC ports are exposed only through authenticated Chisel reverse tunnels, reached through a temporary Cloudflare HTTPS rendezvous. Credentials are generated per run, encrypted to the coordinator's public key, and decrypted only on runner 0. The Chisel server fingerprint is pinned. This is not a public RPC service.

## Interpretation

- A: one host's generation speed.
- B: sum of four independent inference rates; useful for throughput under concurrent requests.
- C: one inference using four remote memory/compute resources; useful for fitting a larger model, but network and RPC overhead may reduce tokens/sec.
- Aggregate nominal RAM is not automatically pooled RAM. The model must be explicitly partitioned and loaded on the remote RPC devices.
- A run is not a pass unless the distributed result succeeds and all four worker graph-execution proofs are present.

No workflow emails or validation-mail notifications are configured. No changes are made to `main`.


## Networking update — Pinggy TCP + Chisel

The initial distributed attempt and the diagnostics retry both failed before RPC transport establishment because worker runners could not resolve the ephemeral `trycloudflare.com` hostname (`no such host`). Chisel server startup and its pinned host fingerprint completed; the failure was DNS resolution of the Cloudflare Quick Tunnel name, not an LFM2 or llama.cpp RPC error.

The benchmark workflow now uses the previously cross-runner-qualified Pinggy TCP ingress instead of Cloudflare Quick Tunnel for the Chisel rendezvous:

- Runner 0 requests a temporary Pinggy TCP endpoint forwarding to its loopback-only Chisel server port.
- Workers connect to that endpoint using Chisel's authenticated, encrypted transport and the published server fingerprint.
- llama.cpp RPC listeners remain bound to `127.0.0.1`; no RPC port is directly exposed.
- The benchmark records the Pinggy tunnel log as run evidence.

Pinggy is the selected ingress for this benchmark retry; this change does not claim the distributed Q8_0 inference has passed. That remains unproven until all four RPC devices join, the Q8_0 model loads, remote graph execution is verified, and a completion response is recorded.


## Fifth-runner control plane and tunnel monitoring

The cancelled Pinggy retry exposed a workflow formatting defect: the rendezvous URL was written with a literal backslash-n suffix, so Chisel rejected the port as invalid. Pinggy itself had allocated a TCP endpoint, and the Chisel server had started. The failure occurred before a Chisel handshake; it was not a DNS failure or an RPC server timeout.

The benchmark now uses five GitHub-hosted runners:

- Runners 0–3 are the four CPU RPC workers. They keep their RPC services bound to loopback and expose them only through authenticated Chisel reverse forwards.
- Runner 4 is a dedicated control plane and distributed inference coordinator. It hosts the Pinggy TCP ingress, Chisel server, per-run authentication, and the Q8_0 coordinator process.
- Runner 4 monitors the four reverse-forward ports continuously and records timestamped up/down state and connection latency in `tunnel-monitor.jsonl` while inference runs.
- Runner 0 still performs the single-host baseline; runners 0–3 perform the independent Q4_K_M replica tests.
- The controller waits up to 10 minutes for the four worker RPC paths and up to 60 minutes for worker credentials, rather than failing on the earlier short artifact-polling window.

The Q8_0 distributed result is still pending. A pass requires all four worker paths to be healthy, the model to load, graph-execution proof from all four workers, and a completed response.
