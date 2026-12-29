# MatrixFlow Hierarchical Lattice Reconstruction — Experiment 1

## Purpose

Test whether eight reusable 8x8-bit basis lattices, selected through an
eight-level binary path, can reconstruct 256 distinct 64-bit outputs from
8-bit requests.

This is a first executable model of the proposed MatrixFlow cube/path idea.
It is a structured-output generator, not yet a general-purpose lossless
encoding of arbitrary 64-bit patterns.

## Architecture

- Root controller receives one 8-bit request.
- Eight binary path levels consume one request bit each.
- Each level selects either no contribution or one shared 64-bit basis lattice.
- Selected lattices are combined with XOR.
- The resulting 64-bit word is presented as an 8x8 binary matrix.
- The controller verifies that the eight basis lattices are linearly
  independent over GF(2).

The eight basis lattices are deterministic and shared configuration. They
are stored once (8 × 8 bytes = 64 bytes). A direct table of 256 64-bit
outputs would occupy 2,048 bytes, so this prototype's basis representation
uses 32 times less payload storage for its selected 256-output family.

## Critical boundary

The 256 requests produce 256 unique outputs because the eight basis vectors
are linearly independent. They do **not** produce every possible 64-bit
matrix. There are 2^64 possible 64-bit matrices, while this 8-dimensional
GF(2) subspace contains 2^8 = 256 outputs.

An arbitrary set of 256 unrelated 64-bit outputs generally needs more than
eight basis vectors or another structured representation. A short request
can select data already shared by sender and receiver; it cannot recreate
unshared arbitrary information from nothing.

## Run locally

```bash
python experiments/reversible_storage/matrixflow_lattice_reconstruction.py
python -m unittest discover -s experiments/reversible_storage -p "test_matrixflow_lattice_reconstruction.py" -v
```

## Acceptance criteria

1. All 256 8-bit requests are accepted.
2. Every request reconstructs exactly one 8x8 matrix.
3. All 256 reconstructed matrices are distinct.
4. The eight basis lattices have GF(2) rank 8.
5. Invalid requests and dependent bases are rejected.
6. No 256-entry output table is stored.

## Next experiments

- Replace the linear XOR composition with multi-cube nonlinear path rules.
- Measure path traversal, reconstruction time and cache behaviour.
- Compare eight shared basis lattices against a direct 256-entry table.
- Test whether a chosen family of real data blocks has reusable lattice
  structure, and measure the residual bits needed for exact reconstruction.
- Extend to x86-64 and ARM64 Actions once the local prototype is stable.
