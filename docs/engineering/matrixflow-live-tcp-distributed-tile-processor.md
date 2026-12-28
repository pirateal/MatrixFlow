# MatrixFlow Live TCP Distributed Tile Processor

Date: 2026-12-28  
Branch: \`matrixflow-cache-hunter-v1\`

## Purpose

Advance the five-node Z16 matrix test from artifact-mediated tile exchange to live MFC1/TCP task and result exchange.

## Roles and data flow

- Node A is the controller and computes rows 0–3 locally.
- Nodes B, C, D and E each expose a temporary Pinggy TCP tunnel to a local MFC1 service.
- The controller connects to each worker's published endpoint.
- The controller sends the deterministic 20×20 input matrices, operation parameters and that worker's four-row assignment.
- Each worker performs its own four-row matrix multiplication over Z16.
- Each worker returns its tile over the same TCP connection using an MFC1 frame.
- The controller validates message identity, row assignment, tile shape and SHA-256 digest, then reconstructs the complete matrix.
- The controller compares all 400 elements against an independently calculated local reference and publishes a result artifact.

## Transport and trust boundary

This is a synthetic test workload only. Pinggy free TCP endpoints are temporary public endpoints; do not transmit credentials, private data or production workloads. MFC1 provides frame integrity checks, not encryption or peer authentication. The run ID, role, target and message ID are checked to reduce accidental cross-run or cross-peer acceptance, but this prototype is not a production security design.

## Success criteria

1. All four remote workers receive tasks over live TCP.
2. All four remote workers calculate their own tiles.
3. All four tiles return over live TCP and pass integrity/shape/identity checks.
4. Controller's local tile plus four remote tiles cover all 20 rows exactly once.
5. All 400 elements match the independent Z16 reference.
6. The workflow records the final result SHA-256.

## Important distinction

The controller sends actual matrix operands and receives computed worker results through MFC1 over live TCP. GitHub Actions artifacts are used only to distribute temporary endpoint metadata and publish the final report. The arithmetic is still a CPU software implementation on ephemeral GitHub-hosted runners, not physical FPGA hardware.

## Next engineering work after validation

- Record per-link request/response bytes, connection setup time, round-trip latency and compute time separately.
- Add a small 1-node versus 2-node versus 5-node benchmark with identical deterministic inputs.
- Replace unauthenticated public test tunnels with authenticated private transport before any non-synthetic data is used.
- Later evaluate direct TCP/QUIC and RDMA/RoCE where the hosts actually expose compatible hardware and networking.


## Verified run — 2026-12-28

GitHub Actions run: https://github.com/pirateal/MatrixFlow/actions/runs/52206874648

- Five of five runner jobs completed successfully.
- Four remote worker tasks were sent and returned over live MFC1/Pinggy TCP.
- Request payloads were 1,997–1,999 bytes per worker; returned result payloads were 369–371 bytes per worker.
- Application payload total across the four remote exchanges: 9,474 bytes.
- Controller reconstructed all 400 output elements and compared them against the single-process Z16 reference.
- Reference mismatches: zero.
- Final result SHA-256: \`afc9eae2333ba1b7bb135a9c6eb18f8cc4014af1d7abe70610196c0595ea5132\`.

The run confirms that the remote workers, rather than the controller, performed their assigned tile calculations. The controller's local tile plus the four TCP-returned worker tiles formed the complete result. This is a functional distributed-compute proof, not yet a scaling or speedup benchmark.


## First timing benchmark — 2026-12-28

Benchmark workflow run: https://github.com/pirateal/MatrixFlow/actions/runs/52207128210

The same deterministic 20×20 Z16 multiplication was repeated 100 times per assigned tile. The controller measured a complete single-runner baseline and then ran the five-node distributed version. All 400 final elements again matched the reference.

| Measurement | Result |
|---|---:|
| Single-runner full-matrix baseline | 0.04743 s |
| Five-node distributed wall time | 3.71690 s |
| Controller local tile compute | 0.00951 s |
| Worker B compute | 0.00578 s |
| Worker C compute | 0.00831 s |
| Worker D compute | 0.00811 s |
| Worker E compute | 0.00656 s |
| Worker TCP round trips | 0.220–0.521 s each |
| Observed distributed/baseline ratio | 0.0128× |

### Interpretation

The first distributed implementation is much slower for this small workload: approximately 78.3 times the single-runner baseline. This is not evidence that distributed processing is inherently slower. It demonstrates that the current control path is dominated by network round-trip and sequential scheduling overhead. Each remote tile needs only about 6–8 ms of CPU time, while each network round trip costs roughly 220–521 ms.

The controller currently sends tasks to workers one at a time. The next benchmark improvement should be concurrent fan-out/fan-in, so all workers calculate while requests are in flight, followed by larger tile sizes that amortize connection and transport costs. Keep the current result as the honest baseline; do not describe this version as a speedup.


## Concurrent fan-out/fan-in benchmark — 2026-12-28

GitHub Actions run: https://github.com/pirateal/MatrixFlow/actions/runs/52207378932

The controller was changed to launch all four remote tile requests concurrently with a thread pool, calculate Node A's local tile while remote work was in flight, and gather remote results as they completed. The five-node live TCP run completed successfully.

| Measurement | Result |
|---|---:|
| Runner jobs | 5/5 successful |
| Remote workers | 4 |
| Matrix output | 400 elements |
| Reference mismatches | 0 |
| Single-runner baseline | 0.03339 s |
| Concurrent distributed wall time | 2.52625 s |
| Controller local tile compute | 0.00667 s |
| Remote worker compute | 0.00557–0.01223 s |
| Remote TCP round trips | 0.116–0.276 s |
| Request payload total | 8,049 B |
| Response payload total | 1,693 B |
| Total application payload | 9,742 B |
| Distributed/baseline ratio | 0.0132× |

The final matrix SHA-256 was identical to the earlier verified live-TCP calculation:
`afc9eae2333ba1b7bb135a9c6eb18f8cc4014af1d7abe70610196c0595ea5132`.

### Interpretation

The concurrent fan-out/fan-in implementation passed its correctness test. It reduced the observed wall time from the earlier sequential run's 3.71690 s to 2.52625 s, about a 1.47× improvement in this pair of runs. This comparison is indicative rather than a controlled performance claim because the GitHub-hosted runner conditions and baseline timings varied.

The distributed run remains much slower than the local baseline for a 20×20 matrix. Remote CPU work is only a few milliseconds per tile, while network round trips are hundreds of milliseconds. The distributed/baseline ratio is approximately 0.0132×, so this is not a speedup result.

The total distributed wall time also exceeds the measured successful round trips. This indicates additional connection-startup, retry, and coordination overhead that the successful round-trip metric alone does not expose. The next revision adds:
- A worker-ready artifact barrier so Node A starts the timed calculation only after all four remote services confirm that they are listening.
- Per-worker connection-attempt counts.
- A shorter retry delay for transient connection failures.

The readiness-barrier revision is a separate follow-up experiment; its performance must be reported only after its own workflow run completes successfully.
