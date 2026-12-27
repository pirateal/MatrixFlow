# MatrixFlow Runner Fabric

**A standalone CPU-runner research and engineering project extracted from MatrixFlow.**

The purpose of this project is to turn temporary GitHub-hosted CPU runners into a measurable, multi-machine compute fabric. It brings together hardware discovery, bidirectional communication, low-precision MatrixFlow computation, distributed task scheduling, logical memory, recovery, multi-peer AI inference, and remote desktop/media experiments.

This project is deliberately CPU-first. GPU/CUDA workers are optional capabilities, not a requirement for the base system.

## Project objectives

1. Discover actual guest-visible CPU, cache, memory, storage, network and accelerator capabilities.
2. Register independent workers and maintain a live resource inventory.
3. Establish the best available communication path: direct RDMA when genuinely usable, direct TCP when reachable, authenticated relay otherwise, and GitHub Artifacts for staged handoff.
4. Run deterministic FP4/INT4 tasks across workers and independently verify every result.
5. Build a distributed runtime with worker heartbeats, task leases, scheduling, bounded queues, logical memory, caching and recovery.
6. Coordinate MatrixFlow tiles and circuit branches through the Virtual Integrated Circuit.
7. Explore multi-peer CPU inference, cache-aware placement and remote media offload.
8. Benchmark end-to-end performance against serial CPU and conventional transport baselines.

## Repository layout

- `experiments/hardware_fabric/` — guest-visible runner hardware scout.
- `experiments/mhrf/` — MatrixFlow Hardware Resource Fabric discovery, transport qualification, relay and RDMA probes.
- `experiments/distributed_tcp_fabric/` — framed TCP, FP4 packing, ODC, VIC, task scheduling, adaptive credits and worker protocols.
- `experiments/mf_drp/` and `experiments/mf_drp_graph/` — reversible FP4 logic, INT4 tiles and graph execution.
- `experiments/mf_drp_scaling/`, `experiments/cpu_lattice_lab/`, `experiments/cache_fabric/` — CPU scaling, lattice, cache and tiled-GEMM experiments.
- `experiments/runner_fabric/` and `experiments/avx2_communication_engine/` — runner scheduling and native CPU communication experiments.
- `experiments/cloudflare_relay/` and `experiments/github_native_fabric/` — outbound relay and GitHub-native exchange.
- `experiments/petals-eight-worker/` — multi-peer CPU model-serving experiments.
- `experiments/remote_media/` and `experiments/single-linux-desktop/` — remote desktop/media experiments.
- `runner-chat/` — authenticated Ollama browser chat hosted on a CPU runner.
- `.github/workflows/` — manually dispatchable and path-scoped runner experiments.
- `docs/` — architecture, evidence, limitations and development plans.

Original source paths are retained where workflows depend on them.

## Start here

1. Read [the runner-fabric architecture](docs/RUNNER_FABRIC_ARCHITECTURE.md).
2. Read [the evidence and status register](docs/VALIDATION_STATUS.md).
3. Read [the transport classification](docs/TRANSPORTS_AND_NETWORKING.md).
4. Start with the protocol tests and the two-/eight-worker TCP workflows.
5. Move to ODC and multi-worker FP4 tasks only after transport integrity passes.

Open **GitHub → Actions** and select a workflow with **Run workflow**. Some workflows are experiments and may require environment-specific support, secrets, Cloudflare deployment, or a compatible private network. Read each workflow's prerequisites before dispatching it.

## Evidence rules

A green workflow is not sufficient by itself to claim a performance gain. Every report must distinguish:

- hardware visible inside a guest from physical host topology;
- local RDMA readiness from a successful peer RDMA transfer;
- direct TCP from TCP through a relay;
- live streaming from artifact-mediated store-and-forward;
- protocol correctness from useful distributed computation;
- compute-only time from complete end-to-end time;
- successful distributed inference from faster inference.

No workflow may report relay throughput as RDMA bandwidth or claim direct peer connectivity when a relay carried the payload.

## Security

Use run-scoped random credentials. Never commit secrets, tunnel URLs, bearer tokens, private endpoint details, or VNC passwords. Public runners are ephemeral. Do not expose unauthenticated file servers or discovery dashboards. The experimental ODC TCP prototype is not production security: protect it with a trusted tunnel or add TLS and per-worker credentials before using it with sensitive data.

## Current project status

The copied technology includes demonstrated multi-worker FP4 computation, eight-peer logical messaging, persistent TCP sessions and recovery, a 12-slot ODC run, two-/four-peer CPU Petals inference, authenticated relay transfer, runner hardware discovery, and remote media tests.

Direct runner-to-runner TCP and end-to-end RDMA remain unproven in the tested GitHub-hosted allocations. Some experimental artifact and model speed-sweep workflows have known failures. See [VALIDATION_STATUS.md](docs/VALIDATION_STATUS.md).

## Relationship to MatrixFlow

This is a focused runner-engineering workspace, not a replacement for the MatrixFlow computational research repository. It preserves the MatrixFlow-specific kernels and protocols needed to develop the distributed runner platform. Future NPU, model and hardware integrations can be added as optional worker capabilities.

## Project extraction

This is a standalone project tree on the `runner-platform` branch of `pirateal/MatrixFlow`. The available GitHub connection can create branches and commit files but does not expose repository creation. Once a separate `MatrixFlow-Runner-Fabric` repository is created, this branch can be migrated there without changing the original `main` branch.


## GitHub Actions activation note

The runner workflows are copied into this project branch. The repository's default branch is still `main`, so GitHub will not deliver `workflow_dispatch` events for these branch-only workflow files yet. GitHub requires a manually dispatched workflow file to exist on the repository default branch. To make this a fully independent operational project, migrate this branch into a new `MatrixFlow-Runner-Fabric` repository and make its project branch the default branch there. Do not change the existing MatrixFlow default branch just to activate this extracted workspace.
