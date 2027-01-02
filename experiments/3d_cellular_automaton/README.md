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

## Eight-runner distributed demonstration

The \`.github/workflows/matrixflow-3d-cellular-automaton-eight-worker.yml\`
workflow runs a real two-generation distributed test:

- Eight independent GitHub-hosted Ubuntu machines: four x86-64 and four ARM64.
- A 2×2×2 decomposition of a 32³ lattice (4,096 cells per worker).
- Each worker executes the bounded \`matrixflow.ca3d.partition_step\` CPU task.
- Each worker returns a packed FP4 partition and SHA-256 digest.
- The coordinator verifies and merges all eight partitions after each generation.
- The final 32³ state is compared byte-for-byte with the serial reference.

The first eight-worker run passed:
[GitHub Actions run 53264395083](https://github.com/pirateal/MatrixFlow/actions/runs/53264395083).

It completed two generations (65,536 cell updates) with exact serial-reference
agreement. All 16 worker invocations (eight per generation) succeeded across
x86-64 and ARM64. Per-partition CPU compute times were approximately 5–9 ms.

**Transport boundary:** this first real multi-machine demonstration uses
short-lived GitHub Actions artifacts to pass packed global state between
generations. It proves independent worker execution, mixed-architecture
correctness, partition integrity and deterministic reassembly. It does not
yet use live peer-to-peer halo messages over the MatrixFlow network overlay.
The worker task contract is deliberately kept transport-independent so the
artifact exchange can later be replaced with the authenticated HyperCloud
gateway/relay.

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


## Authenticated relay framing prototype

`relay_transport.py` defines the first application-level frame contract for
moving halo faces over the existing MatrixFlow Cloudflare WSS relay. Frames are
bound to a run ID, generation, source and destination; include a payload
length and SHA-256 digest; and carry an HMAC-SHA-256 authenticator. The receiver
checks the route, run, digest, MAC, message ID and monotonically increasing
sequence number. The bearer-authenticated WSS session remains the transport
layer; the per-frame MAC is an additional integrity/authentication boundary.

The protocol unit tests pass in the CPU-only correctness workflow. **This is
not yet a live cellular-automaton network run:** the current CA driver still
uses artifact exchange, and the frame protocol has not yet been wired to
persistent worker sessions or six-face neighbour routing. The next step is to
connect this tested framing layer to the relay client and replace artifact
transfers with per-neighbour halo messages.
