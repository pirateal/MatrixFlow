# MatrixFlow Virtual Integrated Circuit (VIC)

## Purpose

VIC is the first software-defined circuit layer for the distributed CPU fabric.
It describes computation as a directed acyclic graph (DAG) of logical elements,
independent of the transport or physical processor that eventually executes
each element.

This is not yet a distributed circuit or a physical integrated circuit. It is
the executable reference model from which partitioning, routing and hardware
backends can be developed and tested.

## Initial node types

| Node | Meaning |
|---|---|
| input | External byte-buffer input |
| identity | Wire/pass-through; also permits fan-out |
| fp4_transform | Packed FP4 nonlinear transform using the existing native C backend when built |
| xor | Bytewise multi-input combining element |

FP4 values are packed two per byte, high nibble first. The transform reuses
MatrixFlow's existing packed operation:

`y[i] = (x[i] * x[i] + 3*x[i] + worker_id + sequence) mod 16`

## Circuit format

A circuit is JSON-compatible and versioned as `matrixflow-vic-v1`.
Nodes reference upstream node IDs. The validator rejects duplicate IDs,
unknown operations, missing dependencies, invalid arity and dependency cycles.
Execution is deterministic and returns each node's output buffer.

## First validation

Run locally or in CI:

```bash
cc -O3 -Wall -Wextra -fPIC -shared experiments/distributed_tcp_fabric/mf_tcp_native.c -o experiments/distributed_tcp_fabric/libmf_tcp_native.so -lcrypto
PYTHONPATH=experiments/distributed_tcp_fabric python3 -m unittest discover -s experiments/distributed_tcp_fabric -p 'test_mf_vic.py' -v
```

The GitHub Actions workflow `.github/workflows/matrixflow-virtual-circuit.yml`
builds the native backend and runs VIC and transport tests.

## Next stages

1. Add explicit circuit ports, typed buffers, dimensions and FP4 lattice metadata.
2. Add circuit partitioning and placement onto worker runners.
3. Compile each runner's local subgraph into a native execution plan.
4. Add remote edges over existing persistent TCP sessions, with bounded queues
   and per-edge credits.
5. Add failure recovery and checkpointed circuit state.
6. Compare circuit execution with task-based scheduling and MPI collectives.

## Clocking and correctness

The design has no shared global clock. Each runner executes locally and
communicates through explicit messages and dependency completion. Real CPUs
still have local clocks; network latency, ordering, backpressure and failures
must be handled explicitly. Every remote edge will need sequence numbers,
integrity checks and defined delivery semantics.
