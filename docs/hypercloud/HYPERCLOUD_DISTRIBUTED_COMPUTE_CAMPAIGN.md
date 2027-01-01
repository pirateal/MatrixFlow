# Hypercloud distributed CPU compute campaign

**Status:** Integrated experimental qualification. The local deterministic workload
suite passes on Ubuntu x86-64 and ARM64. The eight-runner remote workflow has
been added; its first attempt exposed and corrected a GitHub worker-identity
job-name mismatch. Do not treat remote multi-host compute as passed until the
latest campaign workflow publishes a successful report artifact.

## What runs

The campaign is submitted through the existing HardwarePool queue and executed
by eight authenticated MatrixFlow workers over TLS-protected reverse-link
MuxTunnel control streams. The controller and all workers use one SQLite pool
registry, one bounded task lease protocol, and the existing worker process.
The controller-side verifier independently recomputes expected outputs.

The workload set contains 65 tasks across twelve capability families:

| Family | Jobs | Largest case |
|---|---:|---|
| FP4 vector add and XOR | 6 | 1,048,576 cells |
| FP8 byte-cell vector add | 1 | 1,048,576 cells |
| Signed INT32 matrix multiplication | 4 | 192 × 192 matrices |
| Mandelbrot image rendering | 12 | 320 × 192 image, 128 iterations, 16-row tiles |
| SHA-256 | 3 | 64 MiB per job |
| Memory working-set scan | 3 | 64 MiB, three cache-line-stride passes |
| Prime sieve | 3 | Limit 5,000,000 |
| Integer sorting | 3 | 500,000 elements |
| Monte Carlo sampling | 3 | 5,000,000 points |
| FP4 Boolean truth tables | 16 | All 16 two-input Boolean functions |
| Cache access-pattern comparison | 9 | 64 KiB, 512 KiB and 4 MiB working sets across linear, tiled and cache-line-interleaved walks |
| 2D cellular lattice evolution | 2 | 32 × 32 and 64 × 64 Conway Life boards |

Inputs are compact deterministic descriptors. Workers generate their fixtures
locally and return bounded checksums/digests and timing records. The campaign
does not send huge source arrays over the control channel or return large
intermediate matrices/images.

## Execution sequence

1. Eight hosted workers authenticate to one temporary controller through the
   existing pinned-TLS reverse link.
2. The existing HardwarePool must show exactly four active and four standby
   workers.
3. The controller raises active capacity to eight.
4. It waits for a fresh post-promotion heartbeat from every worker before
   submitting compute jobs.
5. Sixty-five independent tasks are enqueued through the existing task
   leases. The first eight are pinned one per worker as an initial participation
   check; the remaining 57 use the ordinary shared queue scheduler. If a
   pinned worker disappears, the existing lease retry path may reassign its
   task to another compatible worker.
6. Workers execute only the named allowlisted capabilities. No shell task or
   arbitrary code execution is enabled.
7. The controller checks each completed output against its deterministic
   reference, verifies the task lease/result identity and captures the event
   trace.
8. The pool returns to four active and four standby workers after all tasks
   complete and verify.
9. The existing worker-loss/standby-promotion and distributed-storage replica
   tests run after the compute campaign.

The remote workflow uses four Ubuntu x86-64 and four Ubuntu ARM64 runners.
Runner inventory is retained with the workflow. Hosted runners are ephemeral
compute guests, not persistent Hypercloud servers.

## Metrics and evidence

The machine-readable report includes:

- total wall time, tasks/second and total work units;
- all 65 task outcomes, assigned worker and architecture;
- per-worker task counts, compute seconds and work units;
- per-capability task counts and compute seconds;
- queue-wait p50/p95/max and end-to-end p50/p95/max;
- worker execution time and exact workload output digests/checksums;
- active/standby capacity before, during and after execution.

The report deliberately does not claim a single shared-memory 32-core machine.
It measures a set of independent workers communicating over the MatrixFlow
network. Distributed speedup should only be calculated against a same-work
single-worker measurement from the same inventory class; this campaign first
establishes correctness, task distribution, networked scheduling and useful
aggregate throughput.

## Run it

The workflow is available at:

```
.github/workflows/matrixflow-hypercloud-compute-campaign.yml
```

Run it manually from the MatrixFlow GitHub Actions page, selecting
**MatrixFlow Hypercloud Eight-Worker Compute Campaign**. The defaults are a
20-minute compute-phase timeout and a 16 MiB storage-replica fixture. The
workflow retains a controller log, the compute report, preflight test output
and one inventory artifact for each of the eight workers.

The local correctness suite can be run with:

```bash
PYTHONPATH=experiments/hardware_pool:experiments/network_node \
  python3 -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v
```

Run a single local worker's workload demo/tests with:

```bash
PYTHONPATH=experiments/hardware_pool \
  python3 -m unittest discover -s experiments/hardware_pool -p 'test_compute_benchmarks.py' -v
```

## Safety and interpretation

- Only fixed, validated computation descriptors are accepted.
- Task input frames and result frames remain bounded by the existing pool RPC
  protocol.
- Worker identity stays bound to the authenticated GitHub Actions job and
  pinned TLS session.
- The reverse relay is the measured network path; this is not called direct
  peer networking.
- The temporary Cloudflare Quick Tunnel is short-lived test ingress only.
- Results are not accepted merely because a process exits zero: every task
  must complete under its current lease and match the controller reference.
- The compute phase is not considered a successful remote scale test if any
  worker does not receive work, any task is unverified, or the pool fails to
  return to its 4+4 baseline.


## Cache and lattice experiment interpretation

The cache-layout workload uses deterministic working sets of 64 KiB, 512 KiB
and 4 MiB. It compares linear traversal, 4 KiB tiled traversal and
cache-line-interleaved traversal while touching the same number of bytes.
The report includes the working-set size, traversal mode, bytes touched,
checksum and traversal digest. These are software access-pattern experiments:
portable Python does not expose reliable per-task hardware cache hit/miss
counters, so the results must not be presented as measured L1/L2/L3 events.
Worker inventory supplies guest-visible cache sizes for later interpretation.

The cellular-lattice workload evolves bounded 2D Conway Life boards with a
non-wrapping dead boundary. It is checked against a separately structured
controller reference implementation and returns only the final board digest
and live-cell count.
