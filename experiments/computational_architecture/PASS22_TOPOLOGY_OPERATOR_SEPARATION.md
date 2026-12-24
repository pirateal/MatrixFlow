# Pass 22 — Separate topology from operator data

## Question

Can the 4D fabric store connectivity independently from its directional coefficients, so the same topology can be reused with different weight fields without rebuilding neighbour links?

## Design

Pass 21 stores each tile's eight 16-bit neighbour indices and eight 8-bit coefficients in one 24-byte array-of-structures (AoS) entry. Pass 22 keeps the same total information but separates it into two arrays:

- topology: eight 16-bit neighbour indices per tile (16 bytes/tile);
- operator field: eight 8-bit GF(16) coefficients per tile (8 bytes/tile).

The topology is immutable during execution. The coefficient field is independently replaceable. The current nonlinear activation remains the same GF(16) inverse-plus-affine S-box, so the benchmark isolates data layout and separation rather than changing the mathematical operator.

Both paths use identical inputs, iteration counts, output checks, and same-process timing. The separated representation is validated against both the row-major reference and Pass 21's interleaved schedule.

## What this enables

A future fabric can hold fixed geometry while changing its operator field: for example, reweighting edges, switching among precomputed coefficient banks, or loading a trained coefficient field. This is an architectural interface experiment, not evidence yet of neural-network acceleration.

## Results

Pending GitHub Actions. The decision rule is empirical: retain the split representation only if its runtime and reconfiguration benefits justify any cache or indirection cost. Both representations should occupy 24 bytes per tile before allocator overhead.
