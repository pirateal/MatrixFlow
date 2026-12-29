# MatrixFlow distributed FP4 logic fabric

This experiment runs the existing C FP4 logic fabric on four independently hosted
Ubuntu workers. The service is opened only through the run-scoped, pinned-TLS,
authenticated MatrixFlow MuxTunnel path. Worker 01 is the coordinator and local
compute node; workers 02–04 accept only the exact FP4 shard-service OPEN metadata
for the active generation and epoch.

## What is executed

- lut2: all 16 four-bit LUT2 truth-table descriptors are applied to 64-lane
  bit-sliced inputs. Each lane returns a 16-bit result containing all descriptor
  outputs.
- alu4: the composed four-bit bit-sliced ALU executes ADD, XOR, AND and OR.
  The existing MF4-0 CPU and exhaustive gate/ALU correctness tests still run
  in the preflight job.

The benchmark walks six logical working-set profiles from 4 KiB to 4 MiB and
three requested work scales (1x, 4x and 16x). Work scales multiply the inner
kernel repetitions while keeping the output bytes fixed, increasing compute
per RPC so we can measure where transport overhead is amortized. Repetitions
are capped at the C ABI quota of 4096; each case records its effective scale
and exact lane-operation count. These are logical input working sets, not
claims about the physical L1/L2/L3 sizes of each hosted runner.

For every mode, working-set size and work scale, worker 01 computes a serial
native C reference, then runs the same deterministic global-index workload
through 1, 2 and 4 workers with four compute slots per worker. The one-worker
case is also the matched application-path baseline: it includes thread scheduling,
shard calls, output reassembly and digest verification. Distributed cases are
compared against that full-path baseline; native kernel-only time is reported
separately. Every returned shard is length-checked and SHA-256 verified, and the
assembled output must byte-match the serial reference before a case is marked PASS.

## Run locally

Compile the shared library and run the local worker-service test:

    cc -O3 -std=c11 -fPIC -shared -DMATRIXFLOW_FP4_LIBRARY \
      -Wno-unused-function experiments/cache_circuits/fp4_logic_fabric.c \
      -o experiments/cache_circuits/libmatrixflow_fp4.so
    PYTHONPATH=experiments/network_node \
      python experiments/network_node/fp4_distributed_overlay_test.py

The secure four-runner workflow is
.github/workflows/matrixflow-secure-mandelbrot-overlay.yml. Its report artifact
contains 108 case records (2 modes × 6 working sets × 3 work scales × 3 worker
counts), per-worker shard counts, CPU compute time, RPC counts, byte totals,
matched full-path timing ratios and exact output hashes.

## Persistent stream and recovery semantics

The coordinator keeps a thread-local authenticated Mux stream per remote worker.
Each worker execution slot reuses its stream for successive shard requests; the
worker-side TCP handler accepts multiple newline-framed JSON requests and
length-bounded binary responses on that same stream. Each response is bound to
the requested worker, task ID, mode, start lane and lane count, and the binary
payload length and SHA-256 are checked before reassembly.

If the stream fails during send or receive, the client discards that stream and
reopens one authenticated Mux stream once, then replays the exact same task.
This is safe for the current deterministic, stateless FP4 kernel; it may repeat
compute if the first response was lost, but it cannot duplicate a state change.
Malformed metadata, worker rejection, quota violations and integrity failures
are not retried. The report records the reconnect count for each successful
shard. This does not by itself recover a failed controller ingress or rebuild
the underlying controller-to-worker MuxTunnel session.
