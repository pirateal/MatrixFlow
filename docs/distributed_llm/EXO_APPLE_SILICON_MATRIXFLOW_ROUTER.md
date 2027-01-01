# EXO Apple Silicon + MatrixFlow router qualification

This branch is the isolated qualification track. It does not modify `main`.

## Immediate gate: one real inference result

The workflow now defaults to one standard `macos-26` Apple Silicon worker. It:

1. Builds EXO and installs its MLX backend.
2. Runs the MatrixFlow router adapter's loopback allowlist and duplex-stream tests.
3. Starts EXO and waits for its local API.
4. Registers `mlx-community/Qwen3-0.6B-4bit`, requests a placement, and waits for the model.
5. Sends three non-streaming requests to EXO's benchmark endpoint and records its measured `generation_stats.generation_tps`, prompt TPS, and token counts.
6. Uploads hardware, EXO commit, logs, placement and inference metrics as a run artifact.

The EXO `/instance/await` endpoint currently constrains `timeout_seconds` to at most 300 seconds. The previous smoke test sent 900 seconds in one request, which caused HTTP 422 before inference. The updated test polls in <=300-second windows for up to 900 seconds total.

The benchmark endpoint is `POST /bench/chat/completions`; it returns `generation_stats.generation_tps` and `generation_tokens`. These are preferable to estimating throughput from wall-clock time and an optional streaming usage field. Three measurements are retained and the median is reported.

## MatrixFlow router adapter

`experiments/distributed_llm/exo_matrixflow_router.py` is an adapter over the existing MatrixFlow network stack, not a second transport implementation. It reuses:

- `experiments/network_node/reverse_tcp_bridge.py` for outbound authenticated worker sessions, rendezvous, and controller routing.
- `experiments/network_node/secure_tls_stream.py` for TLS stream protection and certificate pinning.
- `experiments/network_node/tcp_mux.py` for independent full-duplex streams.
- `experiments/network_node/virtual_port_map.py` for stable worker addresses and exact TCP service allowlists.

Only named loopback services are accepted on a worker. The intended EXO service to route is the Zenoh TCP router endpoint (default EXO router listener is configured by EXO itself; the adapter requires an explicit loopback host/port mapping). The adapter is not a general IP gateway and does not expose arbitrary host/port forwarding.

The controller requires an existing MatrixFlow authenticated rendezvous configuration and TLS certificate/key. It must be run as part of a later two-runner integration workflow with a separate controller endpoint. A single isolated GitHub-hosted runner cannot prove cross-runner EXO clustering. The current one-worker qualification therefore proves local EXO inference and independently unit-tests the router's allowlist and bidirectional stream behavior; it does not claim that the router has yet carried an EXO peer session.

## Current pass criteria

- At least one worker returns a non-empty model response.
- EXO returns positive measured generation TPS and generation token count for all three benchmark requests.
- Preserve per-runner hardware, EXO revision, placement, prompt TPS, generation TPS, and median generation TPS.
- Do not describe two independent runners as one EXO cluster. Native cluster qualification requires EXO membership to show both distinct nodes and a placement that uses both.

## Workflow

`.github/workflows/matrixflow-exo-apple-silicon-qualification.yml` defaults to one worker. Manual dispatch can request 1, 2, 4, or 8 workers, but scale-out should wait until the single-worker inference gate passes. The workflow runs on this isolated branch only.
