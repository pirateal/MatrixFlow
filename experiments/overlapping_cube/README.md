# MatrixFlow Overlapping Rigid-Cube Encoding — v1

**Status:** exploratory software model; CPU tests validate exactness, not hardware speedup.

## Question

Can one physical bit array be reused through several exact coordinate systems and structural views, without copying the underlying information?

The experiment separates physical information (stored bits), views (deterministic alternate addressing), and derived relationships (functions of stored bits, not new independent information).

## Exact capacity

- Cells: 64³ = 262,144.
- Four bits per cell: 1,048,576 bits.
- Packed storage: 131,072 bytes = 128 KiB.
- Possible complete bit patterns: 2^1,048,576.
- Each cell has 16 possible values.

The state count is not the number of independently retrievable facts. Reliable record capacity depends on encoding, access rules, error tolerance, and collisions.

## Views over the same payload

### 1. Rigid orientations

A cube has 48 axis-aligned symmetries: six axis permutations times eight reflections. Each is a bijection over coordinates. It changes address mapping, not stored bits. Each cell address uses 18 bits.

The model exhaustively validates all 48 transforms over all 64³ coordinates.

### 2. FP4 bit planes

Each FP4 cell has four binary planes. A selected plane can be extracted directly from packed nibbles. The source cube remains 128 KiB; no persistent plane copies are kept.

### 3. Hierarchical coordinates

Split each 6-bit coordinate into a 3-bit macro coordinate and a 3-bit local coordinate. This describes the same cell as an 8³ macro-cube address plus an 8³ local-cell address.

### 4. Compact bit-plane operations

Two packed FP4 cubes can be viewed as four independent one-bit fields. A selected plane is packed at four cells per byte (32 KiB per plane), then AND, XOR, or OR is applied bytewise. The output is a derived 32 KiB result; the input cubes are not expanded into per-cell objects and are not mutated.

This is an exact operation model, not proof that it is faster than an optimized native implementation. The temporary output consumes storage while it exists and must be counted.

### 5. Lossy projection and collision accounting

Dropping Z maps 262,144 source cells onto 4,096 (X,Y) coordinates. Each projected coordinate represents 64 source cells. Without additional information, the original Z coordinate cannot be recovered.

## What the current experiment establishes

- Exact packed FP4 capacity and round-trip access.
- All 48 rigid orientation maps are bijective and invertible.
- Hierarchical coordinates reconstruct the original coordinate.
- Plane extraction and bitwise operations agree with a cellwise reference.
- Plane operations leave source payloads unchanged.
- A deliberately lossy projection has 64-to-1 collisions.

## What it does not establish

No additional information capacity, free arbitrary answers, hardware speedup, lower energy, or physical area reduction is demonstrated. A view is useful only if it makes a real workload cheaper after address logic, memory ports, routing, temporary results, and data movement are counted.

## Next experiments

1. Benchmark row-major, tiled, and transformed access for identical workloads.
2. Compare bit-plane operations with scalar FP4 and packed-nibble baselines.
3. Model relation overlays and charge exact metadata bits per edge.
4. Compare sparse edge lists, dense adjacency planes, and computed transforms.
5. Prototype RTL only after software measurements identify a worthwhile access pattern.

## Run

```bash
python -m unittest discover -s experiments/overlapping_cube -p "test_*.py" -v
python experiments/overlapping_cube/run_experiment.py
```
