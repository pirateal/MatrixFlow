# Pass 19 — Four-dimensional Morton tile ordering

Tests whether storing and traversing 4D lattice tiles in interleaved-coordinate (Morton/Z-order) improves locality over row-major tile order.

The experiment precomputes a Morton permutation and all eight neighbouring tile indices. State and input are physically reordered into Morton layout before timing. Both paths use the same 4D weighted GF(16) recurrence, same deterministic data, iteration count, and bit-sliced local tile operations. Morton preprocessing and data reordering are excluded from steady-state recurrence timing; this is explicitly a repeated-use layout experiment, not a one-shot end-to-end conversion benchmark.

Exact output equivalence is checked after mapping the Morton output back to row-major tile identity. The benchmark reports median recurrence time. If Morton is slower, retain row-major; cache-friendly layouts must earn their place empirically.

## Results

Added after CI run.
