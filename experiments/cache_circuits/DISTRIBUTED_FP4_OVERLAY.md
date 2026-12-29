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

The benchmark walks six logical working-set profiles from 4 KiB to 4 MiB. The
repeat count is scaled inversely with profile size to exercise cache reuse while
keeping total lane work broadly comparable. These are working-set sizes, not
claims about the physical L1/L2/L3 sizes of each hosted runner.

For every mode and working-set size, worker 01 first computes a single-runner C
reference. It then schedules the same deterministic global-index input across
1, 2 and 4 workers, with four compute slots per worker. Every returned shard is
length-checked and SHA-256 verified; the assembled output must byte-match the
single-runner reference before a case is marked PASS.

## Run locally

Compile the shared library and run the local worker-service test:

    cc -O3 -std=c11 -fPIC -shared -DMATRIXFLOW_FP4_LIBRARY \
      -Wno-unused-function experiments/cache_circuits/fp4_logic_fabric.c \
      -o experiments/cache_circuits/libmatrixflow_fp4.so
    PYTHONPATH=experiments/network_node \
      python experiments/network_node/fp4_distributed_overlay_test.py

The secure four-runner workflow is
.github/workflows/matrixflow-distributed-fp4-overlay.yml. Its report artifact
contains the 36 case records, per-worker shard counts, CPU compute time, RPC
counts, byte totals, speedups and matching output hashes.
