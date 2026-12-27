# MatrixFlow GitHub Runner Communication Fabric

**Evidence date:** 2026-12-27  
**Status:** Cross-runner binary exchange verified; authenticated four-runner TCP bridge verified; llama.cpp RPC inference not yet tested.

## Executive summary

MatrixFlow has now demonstrated two different forms of communication between independent GitHub-hosted CPU runners:

1. **GitHub-native bidirectional runner exchange:** two independent Ubuntu runner jobs exchanged binary payloads and verified peer-generated responses in both directions. This test passed twice.
2. **Authenticated Chisel TCP bridge:** four separate runner jobs established three authenticated reverse TCP tunnels to Runner 0. Runner 0 sent test payloads through each tunnel to a worker-local echo service and received byte-identical responses. This test passed in two runs.

These are complementary milestones. The first proves cross-runner data exchange and verified response processing through the GitHub Actions artifact service. The second proves that independent runners can establish authenticated TCP paths suitable for connecting a future llama.cpp RPC client to worker-local services.

**Neither test has run llama.cpp RPC or demonstrated distributed model inference.** The evidence below deliberately separates transport validation from model execution.

## Milestone 1 — GitHub-native bidirectional binary exchange

### Workflow

- Workflow: [MatrixFlow GitHub-Native Bidirectional Runner Exchange](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-github-native-bidirectional.yml)
- Implementation: `experiments/github_native_fabric/github_artifact_exchange.py`
- Workflow definition: `.github/workflows/matrixflow-github-native-bidirectional.yml`
- Dedicated test record: [MATRIXFLOW_GITHUB_NATIVE_BIDIRECTIONAL_FABRIC.md](MATRIXFLOW_GITHUB_NATIVE_BIDIRECTIONAL_FABRIC.md)

### Successful runs

| Run | Result | Runner jobs |
|---|---|---:|
| [52101680267](https://github.com/pirateal/MatrixFlow/actions/runs/52101680267) | Success | 2/2 |
| [52101879486](https://github.com/pirateal/MatrixFlow/actions/runs/52101879486) | Success | 2/2 |

Both runs used two independent Ubuntu 24.04 CPU runners, Runner A and Runner B, with a 4 MiB payload configured for each runner.

### Exchange protocol

1. Runner A generates a 4 MiB binary payload and publishes it as a GitHub Actions artifact.
2. Runner B independently generates and publishes its own 4 MiB payload.
3. Each runner waits for and downloads the other runner's payload.
4. Each runner verifies the peer payload's length, role identity and SHA-256 digest.
5. Each runner performs a deterministic CPU-side response transform: reverse the bytes and XOR each byte with `0xA5`.
6. Each runner publishes its transformed response.
7. The original sender downloads the peer's response and verifies the expected transform, byte count and SHA-256 digest.

The workflow logs contain successful `BIDIRECTIONAL_RESPONSE_VERIFIED` results for both directions:

- Runner A received and verified Runner B's 4 MiB response.
- Runner B received and verified Runner A's 4 MiB response.

Each successful run publishes four logical artifacts: A payload, B payload, A response and B response. Both runner jobs completed successfully in both recorded runs. The original test revision used a highly compressible repeating pattern, so its small compressed artifact files must not be interpreted as unusually fast transfer; the verified quantities are the original 4 MiB logical payloads and their checksummed responses.

### What this proves — and what it does not

This is a real cross-runner data-exchange test: two separate CPU runner jobs exchanged binary data, performed work on peer data, and verified returned results.

**Transport qualification:** this workflow uses the GitHub Actions artifact API as the transfer and rendezvous mechanism. It does not create a direct TCP socket between Runner A and Runner B. It proves asynchronous, integrity-checked runner-to-runner data exchange through GitHub's artifact service, not raw peer-network bandwidth or RDMA.

## Milestone 2 — Four-runner authenticated TCP bridge

### Workflow and implementation

- Workflow: [MatrixFlow Secure RPC Transport Bridge](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-secure-rpc-bridge.yml)
- Latest successful run: [52105870129](https://github.com/pirateal/MatrixFlow/actions/runs/52105870129)
- Earlier successful run: [52105615439](https://github.com/pirateal/MatrixFlow/actions/runs/52105615439)
- Bridge design: [SECURE_RPC_BRIDGE.md](SECURE_RPC_BRIDGE.md)
- Worker echo service: `runner-rpc/echo_worker.py`
- Payload verifier: `runner-rpc/verify_bridge.py`

Both recorded runs completed with **4/4 runner jobs successful**.

### Four-runner topology

- **Runner 0:** coordinator, Chisel server and local CPU participant.
- **Runners 1–3:** independent CPU workers. Each starts an echo service bound only to `127.0.0.1:50052`.
- Each worker initiates an authenticated Chisel reverse tunnel to Runner 0.
- Runner 0 receives the worker endpoints on loopback ports `51001`, `51002` and `51003`.
- Cloudflare Quick Tunnel provides HTTPS/WebSocket ingress to the Chisel rendezvous endpoint only. The worker RPC-style service ports are not published as public endpoints.

Logical route:

```text
Worker 1: 127.0.0.1:50052 ─┐
Worker 2: 127.0.0.1:50052 ─┼─ Chisel reverse tunnels ─ Cloudflare HTTPS ingress
Worker 3: 127.0.0.1:50052 ─┘                               │
                                                          ▼
Runner 0: Chisel server ─ 127.0.0.1:51001 / :51002 / :51003
                                    │
                                    ▼
                         Future llama.cpp RPC client
```

### Security measures exercised

- Chisel version 1.13.1 is downloaded and its release archive checksum is verified.
- Runner 0 creates a temporary 3072-bit RSA bootstrap key pair. The private key stays on Runner 0.
- Each worker creates an independent random password and encrypts it with RSA-OAEP/SHA-256 for Runner 0.
- Runner 0 creates a temporary Chisel authentication file from the decrypted credentials.
- Workers pin the Chisel server host-key fingerprint before connecting.
- Worker echo listeners and Runner 0 reverse listeners bind to loopback interfaces.
- Temporary authentication material is removed at the end of the coordinator test. Bootstrap artifacts are configured for one-day retention.

This is an experimental test bridge, not a production security certification. Keep the service loopback-only and do not expose llama.cpp RPC directly to an untrusted network.

### Four-runner payload verification

The verifier sends one 2 MiB payload to each worker's echo service through its reverse tunnel. Each worker returns the identical bytes. Runner 0 checks the returned length and SHA-256 digest.

For the latest successful run, the logs record:

| Worker | Chisel connection latency | 2 MiB echo elapsed | Effective echo payload rate | SHA-256 |
|---|---:|---:|---:|---|
| Runner 1 | 69.2 ms | 0.490 s | 4.08 MiB/s | Pass |
| Runner 2 | 44.3 ms | 0.283 s | 7.06 MiB/s | Pass |
| Runner 3 | 64.6 ms | 0.414 s | 4.83 MiB/s | Pass |

All three reverse listeners became ready. The workflow reported:

- `BRIDGE_PATHS_VERIFIED=3`
- `TOTAL_BYTES_VERIFIED=6291456` (6 MiB of unique test payload)
- Three SHA-256 integrity checks passed.
- All four runner jobs completed successfully.

**Rate interpretation:** the verifier calculates `2 MiB / elapsed time` for a complete echo transaction. A transaction sends 2 MiB to the worker and receives the same 2 MiB back, so the application exchanges 4 MiB round-trip per worker path. The displayed rate is an effective echo-payload rate, not a one-way network bandwidth measurement. The three paths are tested sequentially with a single small payload each; these are not sustained-throughput benchmarks.

The earlier successful bridge run (52105615439) also verified all three paths, with these measured effective echo-payload rates:

| Worker path | Effective echo payload rate | Integrity |
|---|---:|---|
| Runner 0 ↔ Runner 1 | 5.74 MiB/s | Pass |
| Runner 0 ↔ Runner 2 | 23.55 MiB/s | Pass |
| Runner 0 ↔ Runner 3 | 3.14 MiB/s | Pass |

The variation between runs is expected in short tests across ephemeral hosted runners and their network paths. Do not use these small-payload figures as a stable capacity estimate.

## Relationship to the four-worker llama.cpp RPC experiment

The intended experiment has four independent CPU runners. The planning target is 4 vCPUs and 16 GB RAM per runner (16 vCPUs and 64 GB aggregate across four separate machines). That aggregate RAM is **not shared memory**. The communication runs above did not perform a fresh hardware inventory, so the target resource totals should be verified in the inference workflow before reporting them as measured capacity.

The bridge now supplies the connectivity layer needed for the next stage:

1. Build the same llama.cpp revision with `GGML_RPC=ON` on the coordinator and each worker.
2. Replace each worker echo service with `ggml-rpc-server`, still bound to loopback.
3. Keep each Chisel reverse mapping pointed at the worker's local RPC service.
4. From Runner 0, confirm that all three remote RPC devices register alongside its own local CPU backend.
5. Run a small supported model with explicit device placement and inspect logs to verify that layers or tensors really execute on remote workers.
6. Compare a single-runner baseline with four-runner execution. Measure prompt processing, time to first token, decode tokens/s, per-runner CPU utilisation, memory use and bytes transferred.

The first distributed-inference benchmark must prove remote device allocation and numerical correctness before any speedup claim is made. Pipeline/model partitioning may increase available model capacity, but network transfer and stage latency may also reduce single-stream token speed.

## Evidence and reproducibility

All workflow definitions, scripts and run logs are in the MatrixFlow repository. The two-runner and four-runner results are linked above so a future engineer can inspect the original GitHub Actions executions rather than relying only on this summary.

To repeat the tests, manually dispatch the respective workflow from GitHub Actions. The two-runner exchange accepts a payload size in MiB. The four-runner bridge currently performs a fixed 2 MiB echo check on each worker route.
