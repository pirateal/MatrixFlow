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
workload. Worker 01 is configured to disconnect after its first peer report;
the controller and workers are configured for a second generation to exercise
reformation and rejoin.

Preflight completed successfully on the run:
- Secure TLS stream and certificate pinning tests.
- TCP multiplexer graceful shutdown, concurrent streams and unexpected-disconnect tests.
- Native FP4 LUT/ALU and local shard service qualification.
- Reverse-link rendezvous, route and Mandelbrot integration tests.
- A resilience test fixture was corrected to initialize `route_sessions`
  before testing pending-worker release.

At the time of this report, the four independent runner jobs and controller
had started and were still in their live overlay step. No four-runner throughput,
peer-route latency, or fault-recovery result is claimed until the run finishes
and its controller/worker logs are inspected.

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
