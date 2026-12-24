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

## First GitHub CPU validation

The initial full workflow run [51550011194](https://github.com/pirateal/MatrixFlow/actions/runs/51550011194) passed, including the cross-tile exactness test and benchmark.

- Global mesh: 16×16 tiles, each 8×8 nodes = 128×128 = 16,384 nodes.
- Iterations: 8; final state exact match.
- Scalar global-coordinate oracle: 0.986982 ms.
- Bit-sliced cross-tile kernel: 0.046192 ms.
- Observed ratio: 21.367×.
- State payload: 8 KiB bit-sliced versus 16 KiB byte-per-node.

This establishes correct boundary exchange across tile seams and the global torus wrap. The first timing is a small 16K-node workload. The next CI sweep scales the same connected topology to 128×128 tiles (1,048,576 nodes) so the result can be compared with the earlier million-node isolated-tile experiments. As before, this is a scalar-reference comparison, not a SIMD-vs-bit-slice comparison, and it is not an energy measurement.

## Million-node global mesh result

The scaled CI run [51550148880](https://github.com/pirateal/MatrixFlow/actions/runs/51550148880) passed, including the exactness test and full benchmark.

- Global mesh: 128×128 tiles, each 8×8 nodes = 1,024×1,024 = 1,048,576 nodes.
- Iterations: 8; exact final-state match.
- Scalar global-coordinate oracle: 49.697972 ms.
- Four-plane bit-sliced mesh: 2.494677 ms.
- Observed ratio: 19.922×.
- State payload: 512 KiB bit-sliced versus 1 MiB byte-per-node.
- GitHub Actions run: [51550148880](https://github.com/pirateal/MatrixFlow/actions/runs/51550148880), all steps passed.

This is the strongest topology result so far: unlike Pass 10, all million nodes participate in one connected global torus, including communication across tile boundaries and wraparound at the global edge. It is still a comparison against a scalar C++ reference, not an optimized AVX2/SIMD implementation; no energy or hardware-clocklessness claim follows from this timing.
