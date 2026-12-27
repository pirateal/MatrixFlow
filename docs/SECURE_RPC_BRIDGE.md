# MatrixFlow Secure RPC Transport Bridge

Status: **transport bridge verified on four independent GitHub-hosted CPU runners**. The bridge is the transport prerequisite for a later llama.cpp RPC experiment; it does not itself execute llama.cpp.

## Why this exists

The earlier MatrixFlow GitHub-native bidirectional test proved that independent CPU runner jobs can exchange verified binary payloads in both directions using GitHub Actions artifacts. That path is useful for control messages and bulk hand-off, but it is asynchronous store-and-forward—not a live socket.

llama.cpp RPC expects a reachable TCP endpoint for each remote backend. Its RPC server must not be exposed directly on a public network. This bridge creates authenticated reverse TCP paths while keeping the RPC listeners bound to loopback.

## Verified earlier milestone: two-runner bidirectional exchange

The GitHub-native exchange is recorded in [MATRIXFLOW_GITHUB_NATIVE_BIDIRECTIONAL_FABRIC.md](MATRIXFLOW_GITHUB_NATIVE_BIDIRECTIONAL_FABRIC.md):

- [Run #2 — 52101879486](https://github.com/pirateal/MatrixFlow/actions/runs/52101879486)
- [Run #1 — 52101680267](https://github.com/pirateal/MatrixFlow/actions/runs/52101680267)

Both runs passed. Runner A and Runner B each sent a 4 MiB payload and verified a 4 MiB response from the peer. The workflow produced four expected artifacts per run and checked peer identity, length, SHA-256, and exact transformed bytes.

**Transport boundary:** this test used the GitHub Actions artifact service as a store-and-forward relay. It proves bidirectional inter-runner message exchange and integrity, not live TCP streaming, direct sockets, RDMA, or network goodput.

## Four-runner secure topology

- Runner 0 is the rendezvous host and later llama.cpp client.
- Runners 1–3 each run a local test service on `127.0.0.1:50052`.
- Each worker initiates an outbound Chisel reverse-tunnel connection.
- Runner 0 receives loopback-only reverse endpoints on `127.0.0.1:51001`, `51002`, and `51003`.
- For the inference stage, each echo service will be replaced by `ggml-rpc-server`, still bound to loopback. Runner 0's llama.cpp client will connect to the three loopback endpoints and also use its own local CPU backend.

```text
Runner 1: 127.0.0.1:50052 --Runner 2: 127.0.0.1:50052 ---- outbound authenticated Chisel --> Runner 0
Runner 3: 127.0.0.1:50052 --/                         |
                                                     +-- 127.0.0.1:51001
                                                     +-- 127.0.0.1:51002
                                                     +-- 127.0.0.1:51003
                                                     |
                                                llama.cpp client
```

All four jobs are separate runner VMs. Their advertised capacity is a pool, not shared memory.

## Security design implemented

1. The worker echo service binds only to `127.0.0.1:50052`.
2. Chisel is pinned to version 1.13.1; the downloaded release archive is checksum-verified before execution.
3. Runner 0 generates a run-scoped RSA key pair. Only the public key is distributed.
4. Each worker generates a unique random password and encrypts it with RSA-OAEP/SHA-256 before publishing it as a short-lived workflow artifact.
5. Runner 0 decrypts worker credentials locally and creates a temporary Chisel auth file.
6. Workers pin the Chisel server SSH host-key fingerprint when connecting.
7. Cloudflare Quick Tunnel exposes only the Chisel rendezvous endpoint over HTTPS/WebSocket. The Chisel server binds to loopback on Runner 0.
8. Reverse RPC-style listeners bind to Runner 0's loopback interface. No llama.cpp RPC port is published through Cloudflare.
9. Temporary credentials and private-key material are removed during runner cleanup; GitHub-hosted runners are disposable.

Cloudflare provides the reachable HTTPS/WebSocket rendezvous. Chisel provides the authenticated, encrypted SSH tunnel between the Chisel peers and the pinned server identity. The RPC service itself remains private behind that tunnel.

## Verified secure bridge result

Workflow: [MatrixFlow Secure RPC Transport Bridge](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-secure-rpc-bridge.yml)

Successful run: [Run #4 — 52105870129](https://github.com/pirateal/MatrixFlow/actions/runs/52105870129)

Commit tested: `cd9759dbf38ecf88c07e7fe678762b977e290a60`

Recorded result:

| Measurement | Runner 1 | Runner 2 | Runner 3 |
|---|---:|---:|---:|
| Chisel connection latency | 69.195 ms | 44.332 ms | 64.554 ms |
| 2 MiB echo round-trip | PASS | PASS | PASS |
| Measured transaction rate | 4.08 MiB/s | 7.06 MiB/s | 4.83 MiB/s |
| SHA-256 integrity | PASS | PASS | PASS |

- All four workflow jobs completed successfully.
- All three reverse listeners appeared on Runner 0.
- Each worker returned exactly 2,097,152 bytes.
- Total verified payload returned: 6 MiB.
- All three payload SHA-256 digests matched.
- Each worker log recorded a successful Chisel connection.
- The RPC service ports were not publicly exposed.

The rates are calculated from one 2 MiB echo transaction per remote path. They are small-sample end-to-end observations, **not sustained network goodput** and not model inference performance. The connection latency is the Chisel connection measurement reported in the worker log.

## Files

- Workflow: `.github/workflows/matrixflow-secure-rpc-bridge.yml`
- Echo service: `runner-rpc/echo_worker.py`
- Binary integrity test: `runner-rpc/verify_bridge.py`
- This document: `docs/SECURE_RPC_BRIDGE.md`
- Earlier GitHub-native bidirectional exchange: `docs/MATRIXFLOW_GITHUB_NATIVE_BIDIRECTIONAL_FABRIC.md`

## What this proves—and what remains unproven

**Proven:**
- Four independent GitHub-hosted CPU runner jobs can coordinate a secure Chisel rendezvous.
- Three worker-initiated authenticated reverse tunnels can be established concurrently.
- Runner 0 can send binary data through each reverse tunnel and receive the exact bytes back.
- Payload integrity survives the tested path.

**Not yet proven:**
- That the endpoints interoperate with the llama.cpp RPC protocol.
- That a single model is allocated across four CPU backends.
- That the full advertised 64 GB can be used as model memory.
- That distributed inference is faster than one runner.
- That the measured 2 MiB rates represent sustained transport capacity.

## Next stage: actual llama.cpp RPC

1. Build a pinned llama.cpp revision with `GGML_RPC=ON` on all four runners.
2. Replace the three remote echo processes with `ggml-rpc-server`, each bound to loopback.
3. Keep the Chisel credentials, host-key pinning, and reverse listeners unchanged.
4. On Runner 0, enumerate the remote CPU devices and verify that all three register.
5. Run a small CPU-compatible GGUF model with an explicit split over local and remote devices.
6. Capture layer/device allocation, prompt processing, time to first token, decode tokens/s, per-worker CPU and memory, network bytes, and correctness against a single-runner baseline.
7. Only claim distributed execution if the logs prove the same model's layers are actually assigned to multiple CPU backends.

The llama.cpp RPC backend is experimental. Keep this as a disposable test environment and do not expose its unauthenticated RPC listener to untrusted networks.
