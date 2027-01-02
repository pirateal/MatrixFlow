# MatrixFlow 3D Cellular Automaton

CPU-only distributed-computation demonstration using a deterministic 3D,
16-state cellular automaton. Each cell stores one FP4 value (0..15).

## Model

- Cubic lattice with periodic boundaries.
- Six-neighbour von-Neumann stencil (±X, ±Y, ±Z).
- State 0 is quiescent. It becomes active (state 1) when exactly two or
  three neighbours are active.
- Active/refractory states 1..15 advance modulo 16.
- All cells update synchronously from the previous generation.

The local rule is intentionally small and deterministic. It gives us a useful
wave-propagation workload while keeping the reference implementation easy to
audit.

## Current implementation

The \`ca3d.py\` module contains:
- A serial reference implementation.
- A partitioned implementation with explicit one-cell halo exchange.
- Periodic wraparound across global boundaries.
- Deterministic initialization, packed-FP4 round trips, and SHA-256 digests for both logical and packed state.
- A verification mode that compares partitioned output byte-for-byte against
  the serial reference.

The current partitioned runner is a single-process transport simulator: it
models independent subdomains and halo exchange, but does not yet claim that
the blocks are executing on separate networked machines. A CPU-only HyperCloud
worker task now accepts one packed-FP4 halo and returns one packed-FP4 updated
partition, with a size-limited and digest-checked message contract. The next
stage is to connect the coordinator to the authenticated gateway so those
partition tasks execute on actual remote x86/ARM workers.

## Run locally

\`\`\`bash
python experiments/3d_cellular_automaton/ca3d.py --size 32 --steps 20 --partitions 2x2x2 --verify
python -m unittest discover -s experiments/3d_cellular_automaton -p 'test_*.py' -v
\`\`\`

Try larger cubic lattices (dimensions must be divisible by each partition
axis): 64, 128, then 256. The reference implementation is deliberately
separate from the partitioned implementation.

## HyperCloud roadmap

1. **Core correctness:** exact serial-versus-partitioned equivalence.
2. **Worker execution:** run the new `matrixflow.ca3d.partition_step` task on
   CPU-only HyperCloud x86/ARM workers.
3. **Coordinator transport:** submit packed halo messages through the existing
   authenticated gateway and collect digest-verified partition results.
4. **Network halo exchange:** exchange six boundary faces between workers at
   every generation using the existing authenticated MatrixFlow transport.
5. **Federation:** distribute blocks across two HyperCloud groups and measure
   cross-cloud traffic separately.
6. **Scaling and resilience:** compare 1/2/4/8 workers, reassign a failed
   partition, and verify the final global SHA-256 digest.

No CUDA or GPU runtime is used.
