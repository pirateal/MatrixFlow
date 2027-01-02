# HyperCloud four-worker network qualification

Date: 2027-01-02

Branch: `matrixflow-hypercloud-foundation-v1`

## Current four-runner demonstration

Workflow: `.github/workflows/matrixflow-hypercloud-four-worker-demo.yml`

Run: https://github.com/pirateal/MatrixFlow/actions/runs/53231383768

The workflow provisions four independent `ubuntu-24.04` GitHub-hosted CPU runners
(`worker-01` through `worker-04`) plus one controller. It uses the existing
MatrixFlow TUN/MuxTunnel overlay, run-scoped TLS certificate pinning, GitHub
rendezvous, IPv4 peer probes, native FP4 shard service, and a native Mandelbrot
workload. The first version also injected a worker disconnect and attempted to
restart the entire overlay generation in the same run. That combination was
invalid because the controller does not currently support re-admitting workers
into a cluster already marked ready.

Preflight completed successfully on the run:
- Secure TLS stream and certificate pinning tests.
- TCP multiplexer graceful shutdown, concurrent streams and unexpected-disconnect tests.
- Native FP4 LUT/ALU and local shard service qualification.
- Reverse-link rendezvous, route and Mandelbrot integration tests.
- A resilience test fixture was corrected to initialize `route_sessions`
  before testing pending-worker release.

### Run 53231383768: partial pass, overall failed/cancelled

The logs establish the following:
- All four independent runner jobs authenticated with the controller.
- All four TUN links reached the ready state.
- All-to-all IPv4 TCP reachability passed: each worker exchanged a 16,431-byte
  payload with each of the other three workers and verified the returned SHA-256.
- Router statistics reported 429,696 bytes and 650 packets, with zero dropped
  packets in the recorded probe window.

The distributed FP4 workload did not complete. Worker 01 was deliberately
injected to disconnect immediately after the peer reachability report, before
it reported FP4 completion. The controller then repeatedly rejected its
reconnection with `PermissionError: cluster is already in ready state`, and
ultimately failed with `TimeoutError: worker-01 did not report FP4 completion`.
The worker restart attempts for generation 2 then failed because the controller
session/ingress was no longer available; workers logged peer-closed and DNS
resolution errors. The run was subsequently cancelled during cleanup.

No four-worker FP4 throughput, Mandelbrot throughput, or successful overlay
reformation result is claimed from this run.

### Corrective change

The four-worker demo workflow has been changed to run a single stable overlay
generation without injecting a disconnect during the compute workload. The
next qualification should first complete distributed FP4 and Mandelbrot work
across all four peers. Recovery must be tested separately through the existing
lease/scheduler failover campaign, which already exercises worker loss, task
retry, standby promotion, and checksum verification. A future overlay-recovery
test requires explicit controller support for a new generation/epoch and
worker re-admission; simply reconnecting the old worker to a ready cluster is
not a valid recovery protocol.

## Prior completed remote-compute benchmark

Run: https://github.com/pirateal/MatrixFlow/actions/runs/53129985738

This earlier eight-worker HyperCloud compute campaign completed successfully:
- 8 independent Ubuntu workers: 4 x86-64 and 4 ARM64.
- 65 of 65 deterministic tasks completed and independently verified.
- 630,663,972 total work units.
- 32.881611 seconds wall time; 1.977 tasks/second.
- End-to-end latency: p50 1.678775 s, p95 3.374837 s.
- All eight workers returned compute results.
- The campaign restored its 4-active / 4-standby baseline.

The campaign included FP4/FP8 vectors, INT32 GEMM, Mandelbrot tiles, cache
layouts, cellular lattices, memory scans, Monte Carlo, prime sieve, SHA-256,
sorting and FP4 truth tables.

Its failover qualification deliberately dropped `pool-worker-1`. The abandoned
task was retried twice and completed on promoted standby `pool-worker-2` with
the expected SHA-256. A separate 16 MiB distributed-storage qualification
verified the reconstructed data and two replicas.

## Interpretation

The eight-worker run is evidence of real remote CPU execution and task-lease
failover. It is a separate workflow from the current four-runner TUN-overlay
qualification. Do not conflate the local preflight integration tests with the
independent-host run. The current four-runner test must finish with all four
worker identities, peer routes, distributed FP4/Mandelbrot checksums, and
generation-2 recovery visible in its logs before being marked passed.
