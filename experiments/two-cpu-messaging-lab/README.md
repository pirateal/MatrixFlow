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

## Transport-hardening branch: `matrixflow-cpu-tcp-transport-v1`

This development branch strengthens two local package probes:

- ZeroMQ now binds a random loopback TCP port and performs a bidirectional PAIR exchange with a reply/acknowledgement. This replaces the earlier `inproc://` test.
- Dask now requests two separate worker processes (`processes=True`) rather than two workers sharing one process.

These remain **single-runner transport/process tests**. They do not claim direct A-to-B network connectivity across GitHub-hosted runners. The existing artifact-based A → B → A tile round trip remains the cross-runner verification mechanism.

The branch is isolated from `main` so these changes can be validated before merging.
