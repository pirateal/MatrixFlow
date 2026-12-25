# MatrixFlow Overlapping Rigid-Cube Encoding — v1

**Status:** exploratory software model; not a hardware speedup claim.

## Question

Can one physical bit array be reused through several exact coordinate systems and structural views, without copying the underlying information?

This experiment separates:
1. Physical information: the stored bits, which set the information-capacity limit.
2. Views: deterministic ways to address or interpret those same bits.
3. Derived relationships: functions of stored bits. They may be useful, but are not new independent information unless separately stored.

The first model uses a 64×64×64 cube with one FP4 nibble per cell.

## Exact capacity

- Cells: 64³ = 262,144.
- Four bits per cell: 1,048,576 bits.
- Packed storage: 131,072 bytes = 128 KiB.
- Possible complete bit patterns: 2^1,048,576.
- Each individual cell has 16 possible values.

The count 2^1,048,576 is the number of possible states of the whole stored array, not the number of independently retrievable facts or answers. The number of reliably addressable records depends on encoding, access rules, error tolerance, and collisions.

## Three non-duplicating views

### 1. Rigid orientation view

A cube has 48 axis-aligned symmetries: six axis permutations multiplied by eight independent axis reflections. Each symmetry is a bijection over coordinates. It changes the address mapping, not the stored bits.

For N=64, each coordinate component needs 6 bits; a cell address needs 18 bits. Every orientation can be implemented as axis wiring, bit reversal/subtraction from 63, and address assembly. The software model validates all 48 maps over the complete 64³ coordinate domain.

These 48 views are not 48 times more information. They are 48 ways to name the same 262,144 cells.

### 2. FP4 bit-plane view

Each FP4 cell has four binary planes: bit 0, bit 1, bit 2, bit 3. A plane is extracted from the packed nibble; the model does not store four extra arrays.

### 3. Hierarchical coordinate view

Split each 6-bit coordinate into 3-bit macro and 3-bit local parts. This describes the same cell as an 8×8×8 macro-cube address and an 8×8×8 local-cell address. The pair is a lossless decomposition of the original 18-bit coordinate.

## v2: sparse relationship overlays

The next model keeps the 128 KiB FP4 cube as the payload substrate and adds a separate sparse relation layer. A directed edge names a source cell, one of 16 relation types, and a destination cell. The logical record is exactly 18 + 4 + 18 = **40 bits per edge**. These bits are additional metadata; they are not hidden inside the cube and are not free.

Two retrieval paths are compared against identical edge data:
- Full scan: inspect every edge.
- Sorted range lookup: binary-search the packed source/relation prefix, then read its contiguous destinations.

The sorted representation costs 40 bits per edge in the logical model. A future hardware index or per-source directory must be charged separately. Python object overhead is not part of the logical bit format.

A fully dense directed adjacency overlay would require
16 × 262,144² = 1,099,511,627,776 bits (128 GiB) for all 16 relation types, before the original 128 KiB payload. This illustrates why sparse relationships matter.

The tests verify that one source cell can participate in different relation types, sorted lookup matches a full-scan reference, and duplicate edges do not multiply the logical record count. The benchmark is descriptive, not a physical CPU, FPGA, or ASIC speedup claim.

## What this does and does not establish

It establishes exact, collision-free alternate addressing and a costed sparse edge representation. It does not establish extra information capacity, free answers, lower energy, physical area, or hardware speedup.

A view is valuable only if it makes a real operation cheaper, more parallel, or more local after accounting for address logic, memory ports, routing, indexes, and data movement.

## Run

```bash
python -m unittest discover -s experiments/overlapping_cube -p "test_*.py" -v
python experiments/overlapping_cube/run_experiment.py
python experiments/overlapping_cube/benchmark_relations.py
```
