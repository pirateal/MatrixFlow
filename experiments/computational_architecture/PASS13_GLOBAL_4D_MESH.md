# Pass 13 — Globally Connected 4D FP4 Lattice

## Geometry

Each 64-node tile is shaped 2×2×4×4. A cubic tile-grid index is used for each of the four axes, giving a global torus of dimensions 2S×2S×4S×4S. Every node combines its prior state, the two neighbours on each of four axes (eight neighbours total), and a fixed external input before applying the GF(16) inverse-affine S-box.

## Bit-sliced representation

Each tile uses four 64-bit planes. Axis strides are 32, 16, 4, and 1 bits. Generated face masks isolate each axis's first and last coordinate. Shifted interior bits are combined with the matching face from the adjacent tile, including wraparound between the first and last tiles of the global torus.

The scalar oracle indexes all four global coordinates independently and checks the complete final state exactly.

## Validation plan

- Smoke: 2×2×2×2 tiles = 256 nodes, two iterations.
- Full: 12×12×12×12 tiles, each 64 nodes = 1,327,104 nodes, eight iterations.
- Payload: 32 bytes per tile in bit-sliced form versus 64 bytes in byte-per-node form.
- Input encoding is outside timing; recurrence and output allocation are included.

## Interpretation

This tests four-dimensional neighbourhood exchange and nonlinear feedback, not a general neural network or a physical asynchronous processor. Timings compare against a scalar byte-per-node oracle, not an optimized SIMD implementation, and do not measure energy.

## GitHub CPU result

The complete workflow [51550616592](https://github.com/pirateal/MatrixFlow/actions/runs/51550616592) passed, including exactness and benchmark steps.

- Global dimensions: 24×24×48×48 = 1,327,104 nodes.
- Tile grid: 12×12×12×12; tile shape 2×2×4×4.
- Neighbourhood: eight orthogonal neighbours, two per dimension.
- Iterations: 8; exact final-state match.
- Scalar 4D oracle: 90.021232 ms.
- Four-plane bit-sliced kernel: 2.472691 ms.
- Observed ratio: 36.406×.
- State payload: 663,552 bytes bit-sliced versus 1,327,104 bytes byte-per-node.

This is a successful million-plus-node, globally connected 4D recurrence. The ratio is against a scalar byte-per-node reference and does not establish a speedup over optimized SIMD or an energy advantage.
