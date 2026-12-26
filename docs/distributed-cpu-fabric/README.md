# MatrixFlow Distributed CPU Fabric

## Current verified result

MatrixFlow has a working multi-runner TCP task fabric using a temporary reverse TCP tunnel. The runners are separate GitHub-hosted Linux machines. They establish outbound connections; the coordinator exposes its local TCP service through Pinggy's raw TCP tunnel. GitHub Actions artifacts are used only to distribute the temporary endpoint. The actual task and result payloads travel over TCP.

No VPN or Tailscale is used.

## Verified experiments

| Experiment | Result | Run |
|---|---|---|
| Two-runner raw TCP round-trip | PASS; 260-byte request and 72-byte SHA-256 acknowledgement | https://github.com/pirateal/MatrixFlow/actions/runs/51957090894 |
| Three-runner hub | PASS; coordinator plus two concurrent TCP clients | https://github.com/pirateal/MatrixFlow/actions/runs/51957176100 |
| Eight-worker raw TCP fabric | PASS; eight independent clients, 256 FP4 nodes each, bidirectional transform and verification | https://github.com/pirateal/MatrixFlow/actions/runs/51957272549 |
| Eight-worker distributed compute | PASS; coordinator dispatched tasks, workers computed locally, coordinator independently verified results | https://github.com/pirateal/MatrixFlow/actions/runs/51957398415 |
| Sixteen-worker large-tile stress | PASS; 16 workers, 65,536 FP4 nodes each, 1,048,576 nodes total | https://github.com/pirateal/MatrixFlow/actions/runs/51957512166 |

## Sixteen-worker task protocol

The current protocol is a simple binary request/response exchange.

1. Worker opens an outbound TCP connection to the coordinator's public tunnel endpoint.
2. Worker sends `MF4H` plus its one-byte worker ID.
3. Coordinator sends `MF4Q`, the worker ID, and 65,536 FP4 values packed as two 4-bit values per byte.
4. Worker computes locally:

   `y[i] = (x[i] * x[i] + 3 * x[i] + worker_id) mod 16`

5. Worker returns `MF4R`, the worker ID, and the packed result.
6. Coordinator independently recomputes the expected output and verifies every node.

For the 16-worker test:
- FP4 nodes per task: 65,536
- Packed input or output: 32,768 bytes
- Total nodes: 1,048,576
- Coordinator measured window: 20.477 seconds from first accepted connection through final verification.

This is a correctness and communication milestone, not a speedup claim. A proper performance comparison still needs serial baselines, repeated trials, payload throughput, latency distributions, and CPU utilization.

## Network topology

Current topology is hub-and-spoke:

```text
Worker 01 ─┐
Worker 02 ─┤
Worker 03 ─┤
    ...    ├── outbound TCP tunnels ── public TCP relay ── Coordinator
Worker 15 ─┤
Worker 16 ─┘
```

The public relay receives the workers' TCP connections and forwards their byte streams through the coordinator's outbound SSH tunnel. This proves raw TCP communication through a reverse relay. It does not prove direct peer-to-peer TCP without a relay.

The free Pinggy tunnel is temporary (advertised 60-minute lifetime) and its host/port changes on reconnect. It is suitable for experiments, not a persistent production endpoint. See https://pinggy.io/docs/tcp_tunnels/.

## Next engineering steps

1. Move the packet framing, exact-read helpers, FP4 nibble packing, checksums, and retry logic into a reusable MatrixFlow transport module.
2. Add a persistent connection pool so each worker can process multiple tasks without reconnecting.
3. Add task IDs, sequence numbers, payload lengths, checksums, timeouts, heartbeats, and reconnect/retry handling.
4. Add a coordinator scheduler with work queues, worker capability discovery, and deterministic result aggregation.
5. Benchmark 1, 2, 4, 8, and 16 workers against a serial CPU baseline; measure useful operations per second, throughput, latency, and communication overhead.
6. Test larger tiles and real matrix-vector or tensor workloads, then compare the same protocol with local CPU and CUDA execution.
7. Investigate direct IPv6 or simultaneous-open connectivity separately; keep the relay path as a reliable fallback.

## Operational notes

- The workflows live under `.github/workflows/` on branch `matrixflow-two-runner-fabric-v2`.
- The current free relay endpoint is ephemeral and should never be hardcoded.
- GitHub artifacts carry only the endpoint metadata; the task payloads use TCP.
- Never treat a green workflow as proof of TCP success unless the logs contain the worker and coordinator verification markers.
