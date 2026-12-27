# Runner Fabric Architecture

## System layers

```text
                  MatrixFlow Runner Fabric
+----------------------------------------------------------+
| Applications                                             |
| distributed inference | media | batch jobs | simulations|
+----------------------------------------------------------+
| MatrixFlow compute                                      |
| FP4 / INT4 tiles | lattice graph | VIC | native kernels |
+----------------------------------------------------------+
| Open Distributed Computer runtime                       |
| registry | scheduler | leases | logical memory | cache  |
| service discovery | heartbeat | result verification     |
+----------------------------------------------------------+
| Transport selection                                     |
| RDMA/RoCE -> direct TCP/QUIC -> authenticated relay      |
| GitHub Artifacts for staged control/data handoff        |
+----------------------------------------------------------+
| Hardware resource discovery                             |
| CPU | SIMD | cache | NUMA | RAM | storage | NIC | PCIe   |
+----------------------------------------------------------+
| Ephemeral and self-hosted CPU worker machines           |
+----------------------------------------------------------+
```

## Worker lifecycle

1. A worker starts and probes its guest-visible hardware.
2. It registers identity, architecture, CPU slots, memory estimate and supported operations.
3. It establishes an outbound authenticated control/data connection.
4. The coordinator verifies the worker protocol and marks it eligible for matching tasks.
5. A task lease is granted with a task ID and attempt number.
6. The worker retrieves immutable input objects by content digest, computes locally and publishes the result.
7. The coordinator validates task ownership, attempt, payload digest and numerical result.
8. Heartbeats renew live leases; lost workers return unfinished tasks to the pending queue.
9. Workers are drained and deregistered when their runner job exits.

## Transport adapters

All transports carry the same logical MatrixFlow task envelope where practical. The adapter reports the actual path used; it must never silently promote a relay connection to direct TCP or RDMA.

- RDMA: enabled only after provider access, active port/GID, reachable peer and successful verbs data transfer.
- Direct TCP: persistent framed stream between reachable endpoints.
- Relay: both workers initiate outbound connections; the relay forwards authenticated frames.
- GitHub Artifacts: run-scoped store-and-forward, appropriate for staged handoff and control-plane metadata.

## Compute and data model

FP4 values are in the range 0..15 and can be packed two per byte. Frames are versioned, length-bounded and integrity checked. Tasks are deterministic and reference-checked. The coordinator verifies results independently before marking a task complete.

Lattice, INT4 GEMM, graph and VIC operations are compute plugins. The base runtime must remain usable on machines with no GPU. CUDA RPC is optional and enabled only when a worker passes an actual device execution smoke test.

## Scheduling

The scheduler should use measured capability data and live performance, not runner labels alone. The first task wave should distribute at least one task to every eligible worker slot; subsequent work can be opportunistic. Later scheduling should account for transfer cost, CPU throughput, cache reuse, memory capacity, architecture and queue occupancy.

## Required observability

For every worker and task, record:
- worker/host identity (redacted where needed), architecture and capabilities;
- selected transport and whether direct, tunneled or artifact-mediated;
- task ID, attempt, input/output digest and exact verification result;
- queue wait, transfer time, compute time, aggregation time and end-to-end time;
- bytes per direction, message counts, retry count, RTT distribution and worker CPU time;
- memory/cache hit, miss, eviction and pressure metrics.

Never compare compute-only time on one side with end-to-end time on another.
