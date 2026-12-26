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
