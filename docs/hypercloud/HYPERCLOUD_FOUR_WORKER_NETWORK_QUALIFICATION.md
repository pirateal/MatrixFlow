# HyperCloud four-worker network qualification

Date: 2027-01-02

Branch: `matrixflow-hypercloud-foundation-v1`

## Latest four-runner qualification — passed

Workflow: `.github/workflows/matrixflow-hypercloud-four-worker-demo.yml`

Run: https://github.com/pirateal/MatrixFlow/actions/runs/53232247546

The workflow provisioned four independent `ubuntu-24.04` CPU runners
(`worker-01` through `worker-04`) plus one controller. The run used the
MatrixFlow TUN/MuxTunnel overlay, run-scoped pinned TLS ingress, GitHub
rendezvous, native FP4 shard service, and native Mandelbrot tile worker.
All preflight, controller, and worker jobs completed successfully.

### IPv4 peer fabric

All four workers authenticated and reached the overlay-ready barrier.
All-to-all peer reachability passed: every worker exchanged a 16,431-byte
payload with each of the other three workers and verified the SHA-256 result.

The recorded router counters were:
- 428,232 aggregate bytes and 648 packets.
- 107,058 bytes and 162 packets per worker.
- Zero dropped packets in the recorded probe window.

This proves bidirectional data delivery between all four virtual worker
addresses for the tested TCP probe. It does not prove general-purpose
unrestricted IP forwarding.

### Distributed FP4

The controller received a completed report with 108 cases and
`all_hashes_match=true`. The matrix covered LUT2 and ALU4 modes, 4 KiB
through 4 MiB working sets, work scales 1/4/16, and 1/2/4 worker counts.

The 36 four-worker cases were correct, but none beat their matched
single-worker full-path baseline. Across those cases:
- Median four-worker speedup ratio: 0.057x.
- Best four-worker ratio: 0.758x (LUT2, 256 KiB working set, scale 16).
- Four-worker full-path times ranged from about 0.218 to 0.573 seconds.

A ratio below 1.0 means the four-worker full path was slower than the
single-worker full path. This is a correctness and transport qualification,
not a distributed-performance win. The likely dominant cost is moving small
shards through the controller-proxied MuxTunnel path; the next experiment is
to measure authenticated direct peer transport and reduce per-shard round trips.

### Distributed Mandelbrot

The distributed native Mandelbrot job rendered 1920 x 1080 pixels in 8 tiles
across the four-worker allocation. The result was 2,073,600 pixels at about
4.43 million pixels/second, with 0.468423 seconds distributed wall time.
Its SHA-256 exactly matched the native serial reference:
`8000002eeb96f6e001601b7adb6bccdaf79e6f7e949b57f9c67c97d7c98c056f`.

The native serial reference took 0.256018 seconds, so this distributed run
was about 1.83x slower than the native serial implementation
(`end_to_end_speedup_vs_native_serial=0.547`). It was much faster than the
Python reference (9.641 seconds), but the native reference is the relevant
performance comparison.

### Interpretation and next steps

Run 53232247546 is the first completed four-runner qualification on this
branch that proves, in one run:
- Four independently authenticated CPU workers.
- All-to-all IPv4 peer traffic with integrity checks.
- Distributed FP4/ALU shard execution with all reference hashes matching.
- Distributed Mandelbrot output matching the native serial reference.

It does not test overlay generation restart or worker-loss recovery; that was
deliberately removed from this stable compute run after the earlier combined
test exposed that the controller cannot re-admit a worker after the cluster
has entered READY. Keep overlay-generation recovery as a separate milestone.

The next networking milestone is a two-peer direct UDP/QUIC qualification
on this branch, using the existing X25519/AES-GCM rendezvous, pinned run-scoped
QUIC identity, and relay-first path selector. Direct is eligible only after
peer authentication and QUIC handshake completion; the authenticated relay
must remain available as fallback. This first qualification uses one x86-64
and one ARM64 hosted runner. It is not yet a four-peer direct mesh and does
not yet route HyperCloud FP4 jobs over direct QUIC.

## Earlier failed four-runner qualification

Run: https://github.com/pirateal/MatrixFlow/actions/runs/53231383768

The first version injected a worker disconnect during the peer-reachability
phase and attempted to restart the entire overlay generation in the same run.
That combination was invalid because the controller does not currently
support re-admitting workers into a cluster already marked ready.

Preflight and all-to-all IPv4 probes passed, but distributed FP4 did not
complete. Worker 01 was deliberately disconnected before reporting FP4
completion. Its reconnect was rejected with
`PermissionError: cluster is already in ready state`; the controller then
timed out waiting for FP4 completion. Generation-2 restart attempts also
failed after the ingress/controller session was unavailable. No compute
throughput or successful generation-reformation result is claimed from this
run.

The corrective change was to first qualify one stable overlay generation,
without injecting a disconnect into the compute sequence. The next recovery
test requires explicit controller support for a new generation/epoch and
worker re-admission; simply reconnecting a worker to a READY cluster is not a
valid recovery protocol.

## Prior completed eight-worker remote-compute campaign

Run: https://github.com/pirateal/MatrixFlow/actions/runs/53129985738

This separate campaign completed successfully:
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

Its failover qualification deliberately dropped `pool-worker-1`. The
abandoned task was retried twice and completed on promoted standby
`pool-worker-2` with the expected SHA-256. A separate 16 MiB
distributed-storage qualification verified the reconstructed data and two
replicas.

## Evidence boundaries

The eight-worker lease/scheduler test proves task retry and standby promotion.
The four-worker overlay test proves peer reachability and integrity-checked
distributed compute over the current controller-proxied MuxTunnel. Neither
result proves direct peer transport or overlay generation-2 recovery. Keep
these claims separate until those paths have their own independent runs.
