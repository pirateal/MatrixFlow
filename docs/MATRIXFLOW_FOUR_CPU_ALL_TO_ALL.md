# MatrixFlow Four-CPU GitHub-Native All-to-All Fabric

Status: **implemented; awaiting a user-triggered GitHub Actions run**.

## Purpose

Extend the proven two-runner artifact exchange into four independent Ubuntu 24.04 CPU runner jobs. The experiment validates an all-to-all directed communication graph using GitHub Actions artifacts as an asynchronous store-and-forward medium.

## Topology

Workers A, B, C, and D each generate a unique deterministic high-entropy binary payload. Every worker downloads and verifies the other three payloads. It then publishes a receipt recording the three peer payloads it verified. Each source worker downloads the other three receipts and confirms that all three peers acknowledged its exact payload hash and byte count.

This creates **12 directed verified edges** (4 workers × 3 peers), plus 4 payload artifacts and 4 receipt artifacts: 8 immutable artifacts per run.

## Measurements and integrity

The CPU-only script reports:
- Payload generation time and SHA-256 time.
- Artifact rendezvous delay and poll count for each phase.
- Per-peer local file-read and SHA-256 verification times.
- Raw payload bytes, role identity, and checksums.
- Per-worker completion after all three peer acknowledgements.

GitHub Actions step durations and artifact sizes provide the upload/download timing and compression context. The script's local read time is not the same as artifact download time. Any aggregate rate must be labelled end-to-end artifact exchange rate, not network throughput.

Payloads use a deterministic SHA-256 counter stream to reduce compression bias. It is a repeatable benchmark pattern, not a cryptographic random-number generator. The workflow accepts 1–64 MiB per worker.

## Run

Open Actions → **MatrixFlow Four-CPU GitHub-Native All-to-All Fabric** → Run workflow. Start at 4 MiB. Repeat at 16 MiB and 64 MiB; run each size more than once to expose service variability.

Workflow: https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-four-cpu-all-to-all.yml

## Success criteria

A successful run must complete all four matrix jobs and each must print `ALL_TO_ALL_VERIFIED`. Each worker must verify three peer payloads and receive three peer receipts. That establishes all 12 directed logical edges through GitHub's artifact service.

## Boundaries

This does not establish direct runner-to-runner sockets, live streaming, RDMA/RoCE, or physical-host adjacency. GitHub-hosted runners are independent hosted virtual machines whose physical placement and network path are not controlled by this experiment. Artifact-mediated exchange is asynchronous store-and-forward. Use the result as a correctness and scaling baseline before comparing a live TCP/QUIC relay transport.
