# MatrixFlow Conway Life — 20-CPU Distributed Cellular Automaton Plan

**Status:** single-CPU engine and four-worker live halo prototype committed; GitHub validation is pending. The 20-worker scale-out remains proposed.  
**Hardware target:** 20 simultaneously acquired Intel Xeon 6975P-C GitHub-hosted VMs, each reporting 480 MiB of unique guest-visible L3.  
**Branch:** matrixflow-cache-hunter-v1.


## 0. Implementation progress

- [Single-CPU scalar and packed-bit Conway prototype](MATRIXFLOW_CONWAY_SINGLE_CPU_IMPLEMENTATION.md)
- [Threaded kernel and four-partition halo simulator](MATRIXFLOW_CONWAY_PARALLEL_PARTITION_MILESTONE.md)
- [Four-worker live MFC1 halo exchange](MATRIXFLOW_CONWAY_FOUR_WORKER_LIVE_HALO.md)
- Live worker source: `experiments/conway_life/conway_distributed_worker.py`
- Live four-worker workflow: `.github/workflows/matrixflow-conway-four-worker-live.yml`

The four-worker prototype uses a 128 × 128 toroidal board split into four 64 × 64 tiles. Each worker sends its perimeter to its three peers through the authenticated MFC1 message relay, reconstructs its local halo, updates only its tile, and checks every generation against a scalar reference. The workflow has been accepted by GitHub and is queued; do not call the live run successful until all four workers, gateway and cleanup have passed.

## 1. Core idea

Run one large Conway's Game of Life world across 20 independent CPU workers. Each worker hosts a MatrixFlow cellular-automaton engine and owns one rectangular partition of the global 2D grid. It performs as many neighborhood updates as possible using its own cache-resident tile, and exchanges only the cells needed at partition boundaries.

This is a useful MatrixFlow experiment because it combines:

- Dense local Boolean computation.
- Regular 2D multidimensional data layouts.
- Small, structured boundary messages.
- Long-running iterative state and feedback.
- Exact deterministic reference results.
- A clean way to measure the trade-off between local computation and distributed communication.

The 20 L3 caches must be treated as **20 local cache domains**, not one coherent 9.375 GiB shared cache. Every cell belongs to one worker; halo messages transfer copies of boundary state between workers.

## 2. Suggested 20-worker layout

Start with a logical 4 × 5 worker arrangement:

`W(0,0) ... W(0,4)`  
`W(1,0) ... W(1,4)`  
`W(2,0) ... W(2,4)`  
`W(3,0) ... W(3,4)`

Each worker owns a rectangular tile plus a small **halo/ghost border** containing the neighboring cells needed to calculate its next generation.

For Conway's standard 8-neighbor rule, a worker has up to eight adjacent partitions: north, south, east, west and four diagonals. A rectangular decomposition distributes the boundary load in both dimensions. Compare it with a simple 1 × 20 stripe decomposition to see whether the simpler topology is faster for the actual transport.

Use a toroidal world first for deterministic wraparound. Also test a dead-cell exterior (fixed zero boundary), with gliders and oscillators positioned away from the global edge. Define the boundary mode in the run manifest so every worker agrees.

## 3. Local update rule

For each cell:

- A dead cell becomes alive with exactly 3 live neighbors.
- A live cell remains alive with 2 or 3 live neighbors.
- All other cells become or remain dead.

The next generation is computed from the previous generation. Do not update cells in place; use separate current and next buffers so worker iteration order cannot change the result.

### MatrixFlow bit-sliced kernel

For the binary Conway baseline, use a packed 1-bit board. Each 64-bit word represents 64 adjacent cells. Shifted row words expose the eight neighbor masks. Add the eight masks using a carry-save/bit-sliced Boolean network, forming four bit planes for the neighbor count (0–8). Construct masks for count = 2 and count = 3, then apply:

`next = (count_is_3) OR (alive AND count_is_2)`

This creates a strong MatrixFlow logic experiment: neighborhood counting becomes parallel Boolean matrix/bit-plane operations over many cells at once. The kernel should be checked against a simple scalar implementation for every test generation.

### FP4 and multi-state kernel

Do not force FP4 to be the fastest representation for ordinary Conway. Binary Life has only two states, so a 1-bit packed representation is the natural density baseline and may outperform 4-bit storage.

Test both:

1. **Binary bit-plane MatrixFlow:** 1-bit cell state, bit-sliced neighbor arithmetic, Boolean update.
2. **FP4 MatrixFlow:** 4-bit cell state, with values 0 and 1 used for Conway, to measure the cost and benefits of the common MatrixFlow lattice representation.
3. **16-state cellular automaton:** a second workload with 16 possible cell states so all FP4 values 0–15 are useful. Define one deterministic local rule-table first; compare MatrixFlow's FP4 update with a scalar reference.

This gives an honest answer about when FP4 is beneficial and when bit-packing wins. The generalized 16-state automaton is an extension, not Conway's original rule.

## 4. Capacity experiments

Use two buffers (current and next) and count all scratch planes, halo space and metadata in the measured footprint.

For scale intuition only:

- At a 256 MiB total working-set budget, two packed 1-bit boards alone can represent about 1,073,741,824 cells per worker (before halos and scratch).
- Two FP4 boards alone use one byte per cell in total and can represent about 268,435,456 cells within that same 256 MiB budget.
- Across 20 workers, those simple arithmetic equivalents are about 21.47 billion binary cells or 5.37 billion FP4 cells.

These are **storage-capacity calculations**, not claims that the complete workload will fit in usable L3. Cache occupancy, replacement policy, code, temporary bit planes, allocator overhead, VM topology and operating-system activity all affect the practical working-set limit.

Suggested board sizes per worker:

| Square tile | Cells | Two 1-bit boards | Two FP4 boards |
|---|---:|---:|---:|
| 4,096 × 4,096 | 16.8M | 4 MiB | 16 MiB |
| 8,192 × 8,192 | 67.1M | 16 MiB | 64 MiB |
| 16,384 × 16,384 | 268.4M | 64 MiB | 256 MiB |
| 32,768 × 32,768 | 1.07B | 256 MiB | 1 GiB |

Start smaller and sweep working sets through 32, 64, 128, 192, 256, 320, 384 and 448 MiB. For each point measure generation time, cells updated per second, cache-line footprint, and memory working-set size. The large capacity rows are limits for planning, not a requirement to start there.

## 5. Test programme

### Test A — single-worker correctness

Run on one runner before using the network.

- Still lifes: block, beehive and loaf remain unchanged.
- Oscillators: blinker (period 2), toad (period 2) and beacon (period 2) return to their starting states at the expected period.
- Spaceship: a glider advances with the expected orientation and displacement after its known cycle.
- Seeded random worlds: compare every generation with the scalar reference.
- Verify deterministic results across repeated runs and thread counts.

**Pass condition:** exact cell-for-cell equality at every checkpoint, plus identical final state digest.

### Test B — representation and kernel comparison

Run the same initial grids and rule through:

- Scalar byte-per-cell reference.
- Packed 1-bit scalar implementation.
- Packed 64-bit bit-sliced MatrixFlow kernel.
- FP4 MatrixFlow tile kernel using values 0/1.
- A 16-state FP4 cellular automaton for the generalized case.

Test densities of 0.1%, 1%, 5%, 25%, 50%, 75% and 99% live cells. Measure generations/s, cell updates/s, bytes read/written, working-set size and digest. This will reveal whether a density-aware sparse kernel should complement the dense bit-plane engine.

### Test C — cache-resident tile performance

On each exact-match Xeon, sweep the board sizes above and use one, two and four compute threads where that many logical CPUs are visible. Measure:

- Single-thread and multi-thread generations/s.
- Cell updates/s.
- Time in neighbor-count construction versus rule application.
- State-buffer and scratch-buffer footprint.
- Performance as the data set crosses the apparent L3 working-set knee.

Do not assume the reported L3 capacity is the useful tile size. Derive the practical tile budget from measurements.

### Test D — partition-boundary correctness

Use 2, 4 and then 20 logical partitions, initially on one machine. Place known patterns so that they cross:

- A vertical partition edge.
- A horizontal partition edge.
- A four-partition corner.
- The global toroidal wrap boundary.

Test gliders, blinkers, toads and a larger moving pattern. Compare the partitioned board to the monolithic scalar reference after every generation.

This isolates halo indexing and synchronization bugs before real distributed transport is involved.

### Test E — real 20-worker halo exchange

After D passes, assign one tile to each live runner using the 4 × 5 topology. Each worker computes its tile interior while an authenticated communication bridge transfers its halo data.

Compare two protocols:

1. **One-generation exchange:** exchange a one-cell halo every generation. This is the simplest correctness baseline.
2. **Temporal blocking:** exchange a halo k cells wide, compute k local generations, then exchange again. Test k = 2, 4 and 8.

For a radius-one cellular rule, a k-generation local batch needs k layers of correct initial neighboring state. Each worker must update the valid region inward as the batch progresses, and commit only the region whose dependencies are known. Compare every committed generation boundary against the monolithic reference. Temporal blocking may reduce communication frequency at the cost of redundant boundary computation and larger halo messages.

Record payload bytes per edge, messages per generation, end-to-end halo latency, transfer time, synchronization wait, compute time and total generation time.

**Important:** GitHub Actions artifacts are useful for exchanging checkpoints and verifying correctness, but they are store-and-forward. They are not suitable as the per-generation live halo transport for a fast simulation. Use the existing authenticated TCP/relay path for the live test.

### Test F — scale and topology

Compare worker counts 1, 2, 4, 8, 16 and 20.

- **Strong scaling:** fixed global world; increase workers.
- **Weak scaling:** keep each worker's tile fixed; increase the global world.
- Compare 1 × N stripes with 2D worker grids, including 4 × 5.
- Compare k = 1, 2, 4 and 8 temporal blocking.
- Repeat each configuration enough times to report median and tail latency.

Report speedup, parallel efficiency, generations/s, cell updates/s, boundary bytes per cell update and the fraction of time spent waiting for peers.

### Test G — large emergent-pattern experiments

Once the numerical and distributed kernels are proven, run larger seeded worlds:

- A 50%-density random soup for sustained dense update throughput.
- Sparse fields containing many gliders for sparse/dense kernel switching.
- Oscillator and still-life regions mixed with moving patterns.
- A Gosper glider gun and gliders crossing several worker domains.
- Pattern collision fields with deterministic seeds and saved generation checkpoints.

Measure not only raw update speed but also whether the scheduler can adapt to changing cell density and workload locality.

### Test H — resilience and recovery

As a later experiment:

- Checkpoint each worker's owned tile and generation number.
- Stop one worker between generation batches.
- Reassign its tile to a spare worker or restart a replacement.
- Reconstruct its current state from the last consistent checkpoint.
- Resume only when neighboring workers agree on the same generation and tile version.

Verify that recovery produces the same global state digest as an uninterrupted reference run.

## 6. Metrics and output schema

Every run should preserve:

- Rule identifier and boundary mode.
- Global board dimensions, worker grid and tile coordinates.
- Worker identity, CPU model, logical CPUs and visible L3.
- State representation (1-bit, FP4 or 16-state FP4).
- Initial seed and initial-state digest.
- Generation number and per-checkpoint state digest.
- Local compute time, halo transfer time, synchronization wait and total step time.
- Cell updates/s and generations/s.
- Payload bytes, messages per worker and halo width.
- Cache/working-set measurements and thread count.
- Exact reference comparison and error details.

Use one JSON report per worker plus a global coordinator report. Preserve the input seed, rule parameters and code revision for reproducibility.

## 7. Suggested project milestones

| Milestone | Deliverable | Gate |
|---|---|---|
| L1 | Scalar reference + single-runner Life kernel | Pattern and random-grid correctness |
| L2 | Packed 1-bit and MatrixFlow bit-sliced kernel | Exact match; compare throughput |
| L3 | FP4 kernel + 16-state rule | Exact reference for both state models |
| L4 | Multi-partition simulator + halo tests | Seam/corner correctness every generation |
| L5 | Four live CPU workers | Authenticated halo exchange and correct glider crossings |
| L6 | Twenty live CPU workers | 4 × 5 world, measured generation throughput |
| L7 | Temporal blocking + topology tuning | Lower end-to-end generation time without changing results |
| L8 | Recovery and long-running world | Restart and checkpoint correctness |

## 8. Initial recommended run

Start with a 4,096 × 4,096 board per worker (about 16.8 million cells per tile). Compare scalar, packed 1-bit, MatrixFlow bit-sliced and FP4 implementations on one runner. Then run four workers with gliders deliberately crossing partition seams. Only after that passes should the same protocol be expanded to 20 runners.

The central MatrixFlow hypothesis is that **a large number of local cell updates can be performed for every byte transferred across the distributed fabric**. Conway's Life provides a deterministic, easy-to-check workload to measure that ratio. If we can evolve a huge world with exact boundary handling and high cache locality, the same infrastructure can later support reaction-diffusion systems, neural cellular automata, lattice simulations and other local nonlinear tensor workloads.
