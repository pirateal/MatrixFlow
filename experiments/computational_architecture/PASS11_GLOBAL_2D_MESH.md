# Pass 11 — Globally Connected Tiled 2D FP4 Mesh

## Why this pass exists

Pass 10 used 8×8 toroidal tiles, but each tile evolved independently. That validated local two-dimensional bit-plane movement, not a connected large lattice. Pass 11 removes that limitation.

## Global topology

The global torus is composed of an (S\times S) array of 8×8 tiles. The full lattice is (8S\times8S) nodes. Every node combines its prior state, four orthogonal neighbours, and a fixed input before the GF(16) inverse-affine S-box:

`m[y,x] = s[y,x] XOR N XOR S XOR E XOR W XOR input[y,x]`

`s_next[y,x] = SBOX(m[y,x])`

Coordinates wrap at the *global* boundary. At internal tile boundaries, edge bits are imported from adjacent tiles. Only the global outer edge wraps to the opposite side of the full mesh.

## Bit-sliced boundary exchange

Each tile stores four 64-bit planes (32 bytes total). Interior neighbour positions are obtained with word rotations and masked shifts. Boundary rows and columns are replaced with the corresponding edge bits from the north, south, east, and west tile planes. This keeps state in bit-sliced form between iterations; no per-node unpacking occurs in the recurrence.

The scalar oracle indexes global node coordinates independently. It is deliberately straightforward and is used to check every final state exactly.

## Validation plan

- Smoke test: 3×3 tiles = 24×24 = 576 globally connected nodes, four iterations.
- CPU benchmark: 16×16 tiles = 128×128 = 16,384 nodes, eight iterations.
- Compare exact final states and account for 32-byte bit-sliced versus 64-byte byte-per-node state per tile.
- Input encoding occurs before timing; recurrence and output allocation are included.

## Interpretation limits

This is a deterministic cellular update rule on a globally connected torus, not yet a general neural network or a physical asynchronous processor. The benchmark compares bit-sliced C++ with a scalar byte-per-node oracle, not an optimized SIMD baseline. It measures CPU time, not energy. The result will tell us whether cross-tile communication can be implemented correctly and efficiently in the same bit-plane representation.
