# Pass 12 — Globally Connected 3D FP4 Lattice

## Topology

A 3D torus is assembled from a cubic array of 4×4×4 tiles. Each tile has 64 nodes represented by four 64-bit bit planes. For each node, the update combines its own prior state, six orthogonal neighbours (±x, ±y, ±z), and a fixed external input:

`m[z,y,x] = s[z,y,x] XOR X- XOR X+ XOR Y- XOR Y+ XOR Z- XOR Z+ XOR input[z,y,x]`

`s_next[z,y,x] = SBOX(m[z,y,x])`

All three global coordinates wrap at the outer boundary. The six tile-edge exchanges ensure the full volume is connected across every tile seam.

## Bit-sliced mapping

The 64 bits of each plane map to a 4×4×4 cube in z-major order. Fixed masks select the six tile faces. Shifts move interior neighbour bits; face bits are replaced with the corresponding face from the adjacent tile. The recurrent state remains four-plane bit-sliced between iterations.

The scalar oracle uses global 3D coordinates and independent indexing. It checks every final tile exactly against the bit-sliced implementation.

## Validation and benchmark

- Smoke test: 3×3×3 tiles = 12×12×12 = 1,728 nodes, three iterations.
- Full benchmark target: 26×26×26 tiles = 104×104×104 = 1,124,864 nodes, eight iterations.
- State payload: 32 bytes per tile bit-sliced versus 64 bytes per tile byte-per-node.
- Input encoding is outside the timed recurrence; recurrence and output allocation are included.

## Interpretation limits

This tests a true globally connected 3D cellular lattice, not a neural network or a physical asynchronous circuit. Benchmark comparisons are against a scalar byte-per-node C++ oracle, not yet optimized SIMD. Runtime does not measure power. The result tests whether the bit-plane method survives another dimension and six-way neighbour exchange.

## GitHub CPU result

Run [51550371764](https://github.com/pirateal/MatrixFlow/actions/runs/51550371764) passed the complete workflow, including the exactness test and full 3D benchmark.

- Global dimensions: 104×104×104 = 1,124,864 nodes.
- Tile grid: 26×26×26; each tile is 4×4×4.
- Iterations: 8; exact final-state match.
- Scalar 3D oracle: 57.170808 ms.
- Four-plane bit-sliced kernel: 3.505438 ms.
- Observed ratio: 16.309×.
- State payload: 562,432 bytes bit-sliced versus 1,124,864 bytes byte-per-node.

This demonstrates exact six-neighbour boundary exchange in a connected 3D torus at over one million nodes. It remains a scalar-reference comparison rather than an optimized SIMD comparison, and elapsed time is not a power measurement.
