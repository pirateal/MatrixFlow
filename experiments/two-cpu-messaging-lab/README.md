# MatrixFlow Two-CPU Messaging Lab

This experiment compares messaging and distributed-processing packages on two independent GitHub-hosted Linux runners and exercises a small MatrixFlow worker coordinator.

## Packages tested

- ZeroMQ (PyZMQ): local two-endpoint request/reply.
- NATS JetStream (nats-py): durable publish/consume against a local NATS service.
- Open MPI (mpi4py): two-rank local collective communication.
- UCX: native library/toolchain discovery and version report. Cross-host UCX/RDMA is not assumed.
- Dask Distributed: two local workers execute and gather a task.
- Ray: two local CPU workers execute remote tasks.

## MatrixFlow TCP coordinator

`coordinator.py` starts a loopback-only TCP coordinator and two independent worker threads. Each worker registers, sends five sequenced messages, and receives the peer's messages through the coordinator. Payloads contain a 4×4 tile of FP4-like node values (0–15), with SHA-256 checked before forwarding. This proves bidirectional socket messaging, sequencing, and tile integrity between two CPU workers on each runner.

The workflow runs this coordinator test independently on runner A and runner B.

## Two-runner test

Runner A uploads a checksum-protected test envelope; runner B downloads and verifies it. This proves two independent runners can exchange data through GitHub's artifact service.

**Important networking limitation:** the coordinator currently binds to 127.0.0.1 on each runner. It is a genuine TCP test, but it does not yet connect runner A directly to runner B. GitHub-hosted runners normally do not provide unrestricted inbound connectivity between jobs. Artifact handoff is durable cross-runner transport, not a live socket between the two hosts. A later experiment can add a secure overlay or authenticated outbound relay.

## Results

Each package runner emits a JSON report with pass/fail/skip status, versions, elapsed time and error details. The coordinator prints message counts, tile shape, transferred bytes, and elapsed time. A missing optional package is reported as skipped or failed rather than silently counted as a pass.

## Run

The workflow is `.github/workflows/matrixflow-two-cpu-messaging-lab.yml`. It runs on matching pushes and can also be started manually from GitHub Actions.

## Security

No inbound public ports are opened. The coordinator binds only to loopback. No long-lived credentials or public unauthenticated broker are used. The NATS service is job-local and ephemeral.


## Distributed CPU matrix multiplication

The separate workflow `.github/workflows/matrixflow-distributed-matmul.yml` runs a deterministic 64×64 integer GEMM across two independent GitHub-hosted CPU worker jobs.

- A preparation job generates two matrices whose operand values are 0–15 (FP4-like node values), stores them in a SHA-256-protected artifact, and produces a serial int64 reference.
- Two matrix worker jobs receive identical operands and calculate disjoint output row ranges in parallel. Each partial result is independently checksummed.
- An aggregation job downloads both partials, checks worker identity, row ownership, complete non-overlapping row coverage, input/result checksums, and exact equality with the serial reference.

For a 64×64 multiplication this validates 262,144 multiply-accumulate terms (524,288 operations using the conventional two-FLOP count). Accumulation is exact int64; this is **not** claiming that the multiplication itself uses 4-bit arithmetic. Worker compute timings exclude runner startup and artifact transfer, so this first test makes no speedup claim.

Run manually from GitHub Actions or push changes to the workflow/script paths. The resulting JSON report is uploaded as `matrixflow-distributed-matmul-report`.


## Distributed 2D tiled CPU GEMM

The workflow `.github/workflows/matrixflow-distributed-tiled-gemm.yml` divides a 70×70 matrix multiplication into a 5×5 grid of 16×16 output tiles. Edge tiles are smaller (6 elements on the final row/column), so the test exercises uneven boundaries instead of a conveniently divisible matrix.

Two independent CPU jobs own alternating output-tile IDs. Each output tile accumulates products across the K dimension in 16-element blocks. The aggregator checks every worker envelope and every tile checksum, verifies deterministic ownership and exact one-time coverage of all 25 output tiles, then compares the assembled matrix against the serial int64 reference.

Operands contain values 0–15, but are widened to int64 for exact accumulation; this is not an FP4 multiply implementation. The operation count is 343,000 multiply-accumulates (686,000 operations under the conventional two-FLOP count). Worker timings exclude runner startup and artifact transfer, so the workflow does not claim a speedup.

This test proves distributed 2D output-tile execution and exact reassembly. It still replicates the full input matrices to each worker through GitHub artifacts; tile-aware operand distribution and local cache reuse are later optimization steps.


## MatrixFlow Distributed Lattice Memory Engine (DLME)

The workflow `.github/workflows/matrixflow-dlme.yml` validates a first worker-local lattice memory cache across two independent CPU runner jobs.

The input job creates 96×96 source matrices with values 0–15 and serial int64 references for three operations: (A×B), ((A+I)×B), and (A×(B+I)). Each worker receives the initial input artifact once, then retains accessed 16×16 A/B tiles in a bounded LRU cache while executing its assigned output tiles for all three operations. The aggregator verifies tile checksums, ownership, exact one-time coverage, cache hit/miss/eviction statistics, and exact equality with all three serial references.

This is intentionally a local-memory prototype, not unified physical RAM: each runner has its own memory and receives a copy of the input artifact. It tests persistence and reuse of tiles within a worker across multiple matrix operations. It does not yet provide remote memory access, live network transport, a global distributed object store, or a speedup claim. Source FP4-like nodes are widened to int64 for exact accumulation; the multiply is not yet native FP4 hardware arithmetic.


## Transfer-aware DLME scheduler

The workflow `.github/workflows/matrixflow-dlme-sharded.yml` tests worker-specific source-tile placement. A scheduler divides output tile rows between workers, calculates each worker's exact A/B tile dependencies, and creates separate input artifacts. Each compute worker downloads only its own dependency bundle rather than receiving both complete matrices.

For the 96×96 test with 16×16 tiles, each worker receives 18 A tiles for its three output tile rows and 36 B tiles for all K/column combinations: 54 tiles total. The full A+B pair is 72 tiles. In dense int64 logical-value terms, that is 110,592 bytes per worker instead of 147,456 bytes, a 25% reduction in source matrix values assigned per worker. The workflow records logical tile-value bytes; JSON and artifact overhead are not included in that comparison.

The workers reuse the assigned tiles across three operations using a 64-entry local cache. The aggregator checks source and result checksums, worker-specific ownership, cache hits/misses/evictions, exact tile coverage, and equality against all serial references.

This remains a staged artifact-based transfer, not live network requests or unified remote RAM. It is a useful intermediate step toward a real object service where workers request tile IDs on demand, and toward measuring actual bytes on the wire.
