# MatrixFlow Hardware Resource Fabric (MHRF)

**Status:** engineering baseline and implementation plan  
**Branch:** matrixflow-hardware-resource-fabric-v1  
**Date:** 2026-12-27

## 1. Mission

Turn independent compute hosts into a measurable, schedulable MatrixFlow resource fabric. Start with GitHub-hosted CPU runners, then extend to ordinary Linux/Windows hosts, GPU workers and RDMA-capable machines.

The fabric must discover resources, establish a classified transport path, assign useful work, verify results, account for communication and compute costs, and recover from unavailable workers.

## 2. Verified baseline

| Capability | Evidence | Classification |
|---|---|---|
| Two independent Ubuntu runners | .github/workflows/matrixflow-github-native-bidirectional.yml | Implemented |
| Bidirectional 4 MiB binary exchange | GitHub Actions artifacts, SHA-256 and deterministic response verification | Passed per reported run |
| 16x16 / 256-node FP4 tile envelope | .github/workflows/matrixflow-two-cpu-messaging-lab.yml | Implemented artifact round-trip |
| Direct inbound TCP | matrixflow-peer-tcp-probe.yml; documented first probe timed out | Negative reachability result |
| TCP over outbound-established relay | plain-tcp-fp4-baseline.yml on matrixflow-two-runner-fabric-v2 using Pinggy reverse tunnel | Implemented experiment; revalidate measurements |
| Four-peer CPU model partition | matrixflow-petals-four-peer.yml; documented run reports 24/24 blocks, four workers, distributed forward and token generation pass | Functional distributed inference reported |
| Browser Linux desktop | docs/REMOTE_DESKTOP.md | Confirmed working workflow |

### Interpretation rules

1. The GitHub-native bidirectional workflow transfers through GitHub Actions artifacts. It proves independent-runner coordination and integrity, not a live peer-to-peer socket or raw network throughput.
2. The first direct TCP probe failed at inbound connection establishment, consistent with hosted-runner NAT/firewall isolation. This is not an FP4 protocol failure.
3. Pinggy establishes an outbound reverse-tunnel path. Label measurements as relayed TCP, never direct TCP.
4. Petals four-peer inference demonstrates distributed execution through relay circuits. It does not establish speedup until compared with a same-model, same-token-count single-worker baseline.
5. Installing MPI, UCX, NATS, ZeroMQ, Dask or Ray is only a package/capability probe. It does not prove cross-runner connectivity or usable RDMA.

## 3. Architecture

### Resource registry

Each worker publishes a versioned capability record: worker identity and lifecycle; OS/kernel/architecture; CPU model, cores and SIMD; NUMA/cache/RAM; storage capacity and measured I/O; network interfaces, routes, MTU, RTT and reachability; accelerator inventory and verified operation tests; supported transports and measured status.

Every field carries provenance: advertised, detected or measured. A GPU name, RDMA device, installed package or interface capability is not proof that an end-to-end operation works.

### Transport adapters

1. GitHub artifact handoff — delayed control/data exchange for CI experiments.
2. Relay TCP — first practical live transport for hosted runners; outbound-established.
3. QUIC over relay or rendezvous — evaluate after stable endpoint discovery and TCP baseline.
4. Direct TCP/UDP — opportunistic only where inbound reachability is proven.
5. RDMA/RoCE — for compatible physical hosts; require device, link, memory-registration and end-to-end transfer tests.
6. Local IPC/shared memory — fast path for workers on the same host.

Each transfer records path classification, setup time, first-byte latency, RTT distribution, payload throughput, integrity, retries, CPU cost and bytes transferred.

### Work scheduler

Select workers using measured compute, memory, storage and transport costs. Account for communication-to-computation ratio before splitting work. Prefer local execution for small tasks; batch to amortize relay latency; enforce memory limits; track leases, heartbeats, deadlines, retries and idempotency; verify results.

### Distributed memory and storage

Start with explicit ownership and immutable task inputs. Add content-addressed objects (SHA-256), worker-local caches, replicated checkpoints, resumable chunked transfer, bounded in-flight windows and memory-pressure-aware eviction. GitHub artifacts are not shared RAM.

## 4. Milestones

### M0 — Baseline consolidation
- Preserve existing workflows and their meanings.
- Normalize result JSON schemas across artifact, relay and Petals tests.
- Capture run IDs, runner image, timestamp, configuration and checksums.
- Separate functional success from performance claims.

### M1 — Hardware discovery report
- Inventory the 144 GitHub runner candidates referenced by the existing research.
- Record CPU, RAM, cache, storage, network and accelerator visibility.
- Run safe, bounded probes where execution is available.
- Distinguish advertised, detected and measured fields.
- Do not assume all 144 candidates are available until verified.

### M2 — Transport comparison
Run identical payload sizes and deterministic workloads over artifact handoff, Pinggy reverse TCP, Petals/libp2p relay and direct inbound TCP as a reachability control. Add QUIC after a repeatable endpoint path exists. Report setup, first-byte latency, RTT p50/p95, throughput, CPU time, integrity and path classification.

### M3 — Resource registry and worker agent
Define a versioned JSON schema, registration/heartbeat protocol and capability probes. First implementation must run without a GPU and tolerate worker disappearance.

### M4 — Distributed execution prototype
Use a deterministic tiled workload (FP4 tile transforms and CPU matrix workload), explicit assignment, bounded concurrency, checksums and a single-worker baseline. Prove correctness before optimizing throughput.

### M5 — Scheduler and distributed memory
Add hardware-aware placement, chunked transfers, caching, checkpoints and failure recovery. Benchmark useful work per second, not raw link speed alone.

### M6 — Physical hardware and RDMA
Connect compatible physical hosts. Verify RDMA/RoCE at hardware and end-to-end levels, compare with TCP/QUIC, and retain relay fallback.

## 5. Immediate next engineering tasks

1. Build a reproducible runner hardware probe emitting one JSON record per worker.
2. Build a report generator that preserves missing values rather than treating them as zero.
3. Add a common benchmark result schema to existing communication experiments.
4. Re-run artifact and relay workflows; retain raw logs and machine-readable results.
5. Establish a single-runner baseline for the four-peer Petals workload.
6. Implement a minimal registry and worker heartbeat before a general scheduler.

## 6. Acceptance criteria

- Schema-valid, provenance-labelled worker inventory.
- At least two independent CPU workers register and heartbeat.
- A task is assigned, executed remotely and verified.
- Worker disconnection does not corrupt task state.
- Results classify artifact, relay, direct and local paths accurately.
- Distributed performance is compared with a same-workload single-worker baseline.
- Core tests run on CPU-only GitHub-hosted runners.

## 7. Non-goals for the first release

- Claiming RDMA on hosted VMs without verified hardware access.
- Treating artifact handoff as live networking or shared memory.
- Claiming distributed inference is faster merely because multiple peers participated.
- Requiring CUDA/GPU for the core fabric.
- Replacing existing working desktop or remote-media workflows.

## 8. Repository entry points

- .github/workflows/matrixflow-github-native-bidirectional.yml
- experiments/github_native_fabric/github_artifact_exchange.py
- .github/workflows/matrixflow-peer-tcp-probe.yml
- .github/workflows/matrixflow-two-cpu-messaging-lab.yml
- .github/workflows/matrixflow-petals-four-peer.yml
- .github/workflows/plain-tcp-fp4-baseline.yml on matrixflow-two-runner-fabric-v2
- docs/REMOTE_MEDIA_OFFLOAD.md
- docs/REMOTE_DESKTOP.md

This is the MHRF engineering baseline. Update it only when new measurements, code or workflow runs provide evidence; keep planned capabilities explicitly marked as planned.