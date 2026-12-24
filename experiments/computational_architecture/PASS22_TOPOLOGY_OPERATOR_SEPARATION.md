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

GitHub Actions run [51555656472](https://github.com/pirateal/MatrixFlow/actions/runs/51555656472) passed all 22 Python/unit tests and both Pass 22 checks.

- Grid: 12×12×12×12 tiles = 20,736 tiles = 1,327,104 logical nodes.
- Eight iterations, nine timed samples per layout, exact final-state match.
- Interleaved AoS schedule median: 8.323062 ms.
- Separated topology/operator SoA median: 8.290825 ms.
- AoS/SoA ratio: 1.003888×; effectively a tie, not a meaningful speedup.
- Separated schedule construction: 0.328314 ms.
- Both schedules: 497,664 bytes (24 bytes/tile).
- Diagnostic checksum is nonzero.

### Interpretation

Separating the two arrays does not materially improve execution on this workload. It does provide a cleaner reconfiguration boundary: the immutable neighbour graph can be retained while directional coefficient banks are replaced. The benchmark does not yet measure that replacement workload. Keep the split as an architectural option, not as a faster default. More repetitions and hardware performance counters would be needed to resolve a sub-1% difference.
