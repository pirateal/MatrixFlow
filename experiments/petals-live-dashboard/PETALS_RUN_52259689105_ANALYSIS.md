# Petals four-worker cancellation: log analysis

Date: 2026-12-28  
Workflow: [run 52259689105](https://github.com/pirateal/MatrixFlow/actions/runs/52259689105)  
Model: `bigscience/bloom-1b1`  
Branch: `cache-aware-matrixflow-lab`

## Finding

This was not a confirmed failure of bidirectional Petals/libp2p transport. All four worker logs independently show successful DHT bootstrap and established relay circuits:

| Worker | Model blocks | Relay circuits | Loaded blocks | CPU | RAM |
|---|---:|---:|---:|---|---:|
| peer-0 | 0–5 | 5 | 6/6 | AMD EPYC 9V74 | 16 GiB |
| peer-3 | 18–23 | 7 | 6/6 | AMD EPYC 9V45 | 16 GiB |
| peer-1 | 6–11 | 7 | 6/6 | Intel Xeon 6973P-C | 16 GiB |
| peer-2 | 12–17 | 6 | 6/6 | AMD EPYC 9V45 | 16 GiB |

All workers reported four logical CPUs. The four worker jobs did not become ready together: peer-0 loaded at approximately 08:56:38 UTC, peer-3 at 08:58:45, peer-1 at 08:59:34, and peer-2 only at 09:11:34.

The gateway failed earlier, at approximately 09:06:57 UTC, with:

`Petals route timeout: blocks=24/24, missing=[12,13,14,15,16,17], workers=3/4`

The final worker was therefore too late for the gateway's route readiness deadline. The model blocks on that worker did eventually load, but after the gateway had already exited. No distributed generation request was completed in this run, so there is no valid token/s result.

## Separate dashboard startup race

The Cloudflare tunnel was created at 08:50:46 UTC, but its first origin checks at 08:50:56 received connection refused from `127.0.0.1:8000`. The tunnel was launched without waiting for the FastAPI gateway to pass a local health check. Later, the gateway did start, but eventually exited after its Petals route timeout. Cloudflare's origin errors were a consequence of the gateway not being ready or later exiting; they do not establish that the public tunnel itself was the inter-worker data-path failure.

## What the logs establish

- DHT peer discovery and relay circuit creation worked on all four workers.
- Each worker loaded its assigned six BLOOM blocks.
- The gateway discovered only three worker identities before its deadline.
- No successful inference request was issued after full four-worker route readiness.
- The server-side RPC receive and block-compute markers were not exercised by a completed inference request.

## Correct next experiment

1. Inventory six independent runner candidates first, measuring real L1/L2/L3 cache sizes, shared CPU lists, RAM/cgroup limits, NUMA, CPU model/ISA, disk and network.
2. Include x86-64 and ARM64 candidates. Do not assume an ARM runner is slower; benchmark actual performance and verify the Petals dependency stack on both architectures.
3. Select two candidates using the measured inventory. A large shared L3 cache around 260–280 MiB is a strong candidate feature, but also rank memory bandwidth, CPU throughput, RAM and network RTT.
4. Run a two-worker BLOOM-1.1B test with 12 blocks per worker. Co-locate the gateway/client with worker A to avoid a fifth runner; worker B is the remote block host.
5. Add explicit readiness barriers: both worker processes must report DHT ready, relay circuit established, and all assigned blocks loaded before the gateway starts the inference test. Use a longer bounded startup deadline and distinguish worker allocation delay from model load delay.
6. Verify bidirectional application data, not just relay circuits: client-to-worker protobuf request received, worker block compute, worker-to-client protobuf response received, correct tensor shape/checksum, then repeated generation and measured tokens/s.
7. If Petals/libp2p relay data streams fail after readiness, reuse the existing MatrixFlow MVTCP TUN/WebSocket relay work as a separately instrumented transport path. Do not replace Petals transport before the logs prove it is failing.

## Six-runner acquisition workflow

Added `.github/workflows/matrixflow-six-runner-acquisition.yml`. It provisions six concurrent candidates (three Ubuntu x86-64 and three Ubuntu ARM64), measures cache hierarchy, CPU, memory, NUMA, storage and bounded network performance, and uploads one JSON inventory artifact per candidate.

The workflow is configured for manual dispatch and a push trigger on its own file. No successful acquisition run has yet been observed; candidate inventory and cache rankings remain unmeasured.
