# Hypercloud distributed compute qualification plan

## Objective

Measure whether a live MatrixFlow HardwarePool-backed Hypercloud deployment can
turn multiple independent Ubuntu x86-64 and ARM64 machines into a useful
coordinated execution pool. The experiment must distinguish useful aggregate
compute from time spent in scheduling, serialization, TLS, relay transport,
storage, and runner startup.

This is a qualification plan, not a claim that the benchmark has already run.
Use the existing HardwarePool, authenticated reverse-link/MuxTunnel, WorkerRuntime,
and DistributedStorageVolume. Do not introduce a parallel transport or worker
registry for this test.

## Test topology

- One controller owns the durable SQLite HardwarePool and records all timings.
- Up to eight independently provisioned workers join over the existing
  authenticated reverse-link fabric.
- Start with 4 active + 4 standby, matching the existing pool capacity model.
- Capture actual guest-visible architecture, logical CPU count, cache hierarchy,
  memory, disk and network-interface inventory on every worker.
- Record runner identity, job start/end, and worker reconnects. GitHub-hosted
  runners are ephemeral guests, not a persistent server.
- Keep the dashboard read-only and point it at the same pool database and
  storage indexes used by the experiment.

## Workload suite

### A. Control-plane and scheduling
1. One worker, one task: baseline enqueue-to-claim, execution, completion.
2. Queue bursts of 16, 64, 256 and 1,024 small independent tasks.
3. Repeat with 1, 2 and 4 active workers; then with 4 active + 4 standby.
4. Measure queue wait, execution time, completion latency, tasks/s, retries,
   worker utilization and per-worker task distribution.
5. Compare a local direct WorkerRuntime call against a task sent through the
   complete pool/transport path to isolate orchestration overhead.

### B. Real CPU workloads
Use deterministic inputs, fixed seeds and independently verified checksums.

- FP4 vector arithmetic: 256, 4,096 and 65,536 cells; add, XOR and truth-table
  evaluation. Validate every result or its canonical digest.
- Integer matrix multiplication: small and medium tiles with exact INT32
  reference checks. Include scalar and blocked kernels so cache effects can
  be measured separately from distributed scheduling.
- Mandelbrot: partition a fixed image into independently schedulable tiles;
  compare the reconstructed image checksum with a single-process reference.
- SHA-256: hash independent 1 MiB, 16 MiB and 64 MiB fixtures. This measures
  CPU hashing throughput, not cryptographic network throughput.
- Memory/cache: repeated working sets sized to fit within and exceed observed
  L1/L2/L3 capacities. Report per-worker hardware inventory beside results.

Do not compare different algorithms or different total work when calculating
speedup. First run identical total work at each worker count, then separately
run a fixed-duration throughput saturation test.

### C. Inter-worker communication
1. Authenticated worker registration and heartbeat stability.
2. Worker A -> controller -> worker B message round trips with payloads of
   1 KiB, 64 KiB, 1 MiB and 8 MiB.
3. Bidirectional concurrent transfers and fan-out/fan-in.
4. Sustained throughput for 30 seconds and latency distributions (p50/p95/p99).
5. SHA-256 verification at receiver; record bytes, retries, disconnects and
   relay path. Do not label controller-mediated relay as direct peer traffic.

### D. Distributed storage
1. Upload deterministic 1 MiB, 16 MiB, 64 MiB and (if resource limits allow)
   256 MiB blobs.
2. Replicate to at least two distinct workers; record acknowledgements and
   per-replica duration.
3. Retrieve from a replica other than the primary and verify whole-file SHA-256.
4. Interrupt an upload and resume missing chunks.
5. Make the primary unavailable and prove a replica can still serve the blob.
6. Report storage write/read throughput separately from network-only throughput.

### E. Reliability and recovery
1. Terminate one active worker while it owns a leased task.
2. Confirm lease recovery, standby promotion and exactly one accepted result.
3. Disconnect/reconnect a worker and observe route/session recovery.
4. Restart the controller from persisted state and verify task/worker recovery.
5. Repeat under concurrent compute and storage traffic.

## Required metrics

For every run preserve raw per-task records and a machine-readable summary:

- worker count, active/standby counts, architecture and observed hardware
- submitted, claimed, completed, failed, retried and recovered task counts
- queue wait, execution, end-to-end latency (p50/p95/p99)
- tasks/s, useful operations/s, bytes/s and scaling efficiency
- per-worker CPU time/utilization where measurable
- network payload size, RTT, throughput, retransmits and checksum results
- storage upload/download/replication throughput and replica verification
- startup/acquisition time, lost workers, failover and recovery duration

Report speedup as single-worker wall time divided by N-worker wall time for the
same total work. Report efficiency as speedup divided by N. Also show the
single-worker baseline and orchestration-only overhead; never imply that eight
4-vCPU guests are one 32-core shared-memory CPU.

## Execution order

1. Inventory and connectivity smoke test.
2. Single-worker baseline.
3. Two-worker x86/ARM mixed run.
4. Four-worker run.
5. Eight-worker 4-active/4-standby run.
6. Compute scaling suite.
7. Communication and storage throughput.
8. Fault injection and controller recovery.
9. Repeat the most important tests to quantify run-to-run variance.

Start with modest payloads and short runs. Increase sizes only after correctness,
resource limits and cleanup have been verified. Preserve results, raw logs,
hardware inventory and exact commit SHA in GitHub artifacts and documentation.

## Safety and interpretation

- No arbitrary shell task capability; workloads are a fixed allowlist.
- No public dashboard deployment without authentication and TLS.
- No Tailscale dependency.
- Use the existing authenticated relay; direct peer networking is a separate
  capability and must be measured independently.
- Hosted runner cohorts are a temporary distributed test fleet, not a durable
  Hypercloud host. A persistent server deployment requires an actual registered
  self-hosted runner or an explicitly configured deployment connection.
- A benchmark only passes when every task result is verified and the raw
  measurements are retained.
