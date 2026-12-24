# Pass 17 — Four-Dimensional FP4 Lattice Across L3 Cache Capacity

## Hypothesis

The Pass 14/15 weighted 4D lattice is small relative to a large last-level cache (LLC). Pass 17 scales the same bit-sliced 4D topology so the working set approaches and then exceeds the 260 MiB LLC reported by the GitHub-hosted Xeon Platinum 8573C runner.

The CPU runner reports a 260 MiB L3 cache. This is a shared cache resource, not a private 260 MiB cache guaranteed to this four-logical-CPU job. Other runner activity and cache partitioning can affect effective capacity.

## Lattice

Each tile contains 64 FP4 nodes arranged 2×2×4×4. Each node has eight directional couplings across four dimensions. The existing weighted GF(16) neighbour transform and nonlinear S-box are used.

Each bit-sliced tile is four uint64 planes = 32 bytes. During the recurrence the implementation retains:
- original state (32 bytes/tile),
- input (32 bytes/tile),
- working state copy (32 bytes/tile),
- next-state buffer (32 bytes/tile).

This gives an estimated peak payload of 128 bytes per tile, excluding vector metadata, code, stack, and allocator overhead. It is an estimate of allocated data payload, not a measured hardware cache-resident byte count.

## Capacity sweep

The full sweep uses 4D tile grids with side lengths 8, 12, 16, 20, 24, 28, 32, 36 and 40. Side 36 is approximately 205 MiB of estimated peak payload; side 40 is approximately 313 MiB and should exceed the reported LLC capacity.

One recurrence iteration is measured by default, with a warm-up and three timed repetitions. The benchmark reports median latency and logical node-iterations/second. Input generation is outside timing; recurrence allocation, tile traversal, boundary exchange, weighted GF(16) operations and nonlinear transform are inside timing.

## Interpretation limits

A working-set estimate below 260 MiB does not prove every byte resides in L3. Code, other processes, cache associativity, memory traffic and shared LLC occupancy matter. The experiment measures latency/throughput across capacity regimes; it does not claim zero-latency or clockless computation. Future work should collect hardware LLC-miss counters where permissions allow and compare a cache-blocked/streaming baseline.
