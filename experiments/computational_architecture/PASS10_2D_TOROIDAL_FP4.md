# Pass 10 — 8×8 Toroidal FP4 Lattice

## Topology

Each 64-node tile is an 8×8 torus. Every node receives its own prior state, four orthogonal neighbours (north, south, east, west), and a fixed external input. Edges wrap around both dimensions.

For row r and column c:

`m[r,c] = s[r,c] XOR s[r-1,c] XOR s[r+1,c] XOR s[r,c-1] XOR s[r,c+1] XOR x[r,c]`

All coordinates wrap modulo 8. Then:

`s_next[r,c] = SBOX(m[r,c])`

## Bit-plane implementation

A 64-bit word represents one bit plane across the complete tile. North/south are 8-bit rotations of each plane. East/west are masked per-byte shifts with row-local wraparound. The four planes are combined with XOR and passed through the same bit-sliced GF(16) inverse-affine S-box used in Pass 8.

The scalar oracle independently uses explicit row/column indexing and a precomputed S-box table. Final states are compared exactly after all iterations.

## Validation and benchmark

The smoke test uses 67 tiles (4,288 nodes), deliberately testing multiple tiles. CI benchmarks 16,384 tiles (1,048,576 nodes) over eight iterations. Inputs are encoded before timing; recurrence and output allocation are timed in both implementations.

The payload is 32 bytes per tile in bit-sliced form versus 64 bytes in byte-per-node form. Conversion/interface overhead is not included.

## Why this is a meaningful next step

The earlier feedback lattice connected each node along a one-dimensional ring. This test moves to a two-dimensional topology with four directional neighbour connections. It checks whether bit-plane rotations and masked shifts can propagate local information across a spatial lattice while retaining exact 4-bit nonlinear state.

This remains a fixed-rule cellular computation, not yet a general neural network, matrix contraction, or clockless physical processor. The next stage is to couple tiles across tile boundaries and introduce heterogeneous learned connection masks/weights.
