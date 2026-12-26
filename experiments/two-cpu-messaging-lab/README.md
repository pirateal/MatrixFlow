# MatrixFlow Two-CPU Messaging Lab

This experiment compares messaging and distributed-processing packages on two independent GitHub-hosted Linux runners.

## Packages tested

- ZeroMQ (PyZMQ): local two-endpoint request/reply.
- NATS JetStream (nats-py): durable publish/consume against a local NATS service.
- Open MPI (mpi4py): two-rank local collective communication.
- UCX: native library/toolchain discovery and version report. Cross-host UCX/RDMA is not assumed.
- Dask Distributed: two local workers execute and gather a task.
- Ray: two local CPU workers execute remote tasks.

## Two-runner test

The workflow runs the same package probes on runner A and runner B. Runner A uploads a checksum-protected test envelope; runner B downloads and verifies it. This proves two independent runners can exchange data through GitHub's artifact service.

**Important networking limitation:** GitHub-hosted runners normally do not provide unrestricted inbound connectivity between jobs. Artifact handoff is durable cross-runner transport, not a live ZeroMQ/NATS/MPI socket between the two hosts. The package probes therefore test real live communication locally on each runner, while the artifact step tests cross-runner exchange. A later experiment can add a secure overlay network if a suitable authenticated tunnel is available.

## Results

Each runner emits a JSON report with pass/fail/skip status, versions, elapsed time and error details. A missing optional package is reported as skipped or failed rather than silently counted as a pass.

## Run

The workflow is `.github/workflows/matrixflow-two-cpu-messaging-lab.yml`. It runs on matching pushes and can also be started manually from GitHub Actions.

## Security

No inbound ports are opened on the runner. No long-lived credentials or public unauthenticated broker are used. The NATS service is job-local and ephemeral.
