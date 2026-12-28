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
