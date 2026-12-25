# MatrixFlow Overlapping Rigid-Cube Encoding — v1

**Status:** exploratory software model; not a hardware speedup claim.

## Question

Can one physical bit array be reused through several exact coordinate systems and structural views, without copying the underlying information?

This experiment deliberately separates three ideas:

1. **Physical information:** the stored bits, which set the information-capacity limit.
2. **Views:** deterministic ways to address or interpret those same bits.
3. **Derived relationships:** functions of stored bits. They may be useful, but are not new independent information unless separately stored.

The first model uses a 64×64×64 cube with one FP4 nibble per cell.

## Exact capacity

- Cells: 64³ = 262,144.
- Four bits per cell: 1,048,576 bits.
- Packed storage: 131,072 bytes = 128 KiB.
- Possible complete bit patterns: 2^1,048,576.
- Each individual cell has 16 possible values.

The count 2^1,048,576 is the number of possible states of the whole stored array, not the number of independently retrievable facts or answers. The number of reliably addressable records depends on the encoding, access rules, error tolerance, and collisions.

## Three non-duplicating views

### 1. Rigid orientation view

A cube has 48 axis-aligned symmetries: six axis permutations multiplied by eight independent axis reflections. Each symmetry is a bijection over coordinates. It changes the address mapping, not the stored bits.

For a side length N=64, each coordinate component needs 6 bits; a cell address needs 18 bits. Every orientation can be implemented as axis wiring, bit reversal/subtraction from 63, and address assembly. The software model validates all 48 maps over the complete 64³ coordinate domain.

These 48 views are not 48 times more information. They are 48 ways to name the same 262,144 cells.

### 2. FP4 bit-plane view

Each FP4 cell has four binary planes: bit 0, bit 1, bit 2, bit 3. Reading a plane across the cube produces a binary 64³ field. All four planes reconstruct the original FP4 value exactly. No separate plane arrays are stored in this model; a plane bit is extracted from the packed nibble.

### 3. Hierarchical coordinate view

Split each 6-bit coordinate into a 3-bit coarse coordinate and a 3-bit local coordinate. This describes the same cell as:
- an 8×8×8 macro-cube address; and
- an 8×8×8 local-cell address inside that macro-cube.

The pair of addresses is a lossless decomposition of the original 18-bit coordinate. It does not add capacity, but may help bank, tile, or cache organization.

## What this does and does not establish

It establishes exact, collision-free alternate addressing for the tested transformations and a concrete packed FP4 representation.

It does **not** establish:
- extra information capacity from multiple views;
- faster access on a CPU or FPGA;
- lower energy or physical area;
- free answers to arbitrary queries;
- that all cube symmetries are useful for a workload.

A view is valuable only if it makes a real operation cheaper, more parallel, or more local than the baseline after accounting for address logic, memory ports, routing, and data movement.

## Next experiments

1. Compare row-major, tiled, and orientation-based access for identical workloads.
2. Test whether multiple views help locate related values without materialized duplicate indexes.
3. Add a controlled collision experiment for non-bijective projections and quantify the information lost.
4. Explore multi-axis relationships as sparse overlays over the same physical cells, explicitly charging bits for stored edges/metadata.
5. Only then prototype RTL: address permutation, packed FP4 read, bit-plane extraction, and bank-conflict measurement.

## Run

```bash
python -m unittest discover -s experiments/overlapping_cube -p "test_*.py" -v
python experiments/overlapping_cube/run_experiment.py
```
