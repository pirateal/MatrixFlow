# MatrixFlow 2×2 pair-cube mesh — Stage 1D

Four pair-cubes occupy a 2×2 lattice. Their four local 64-bit partial states
are calculated once and shared by two alternative merge paths:

- Horizontal then vertical: merge the two rows, then merge row results.
- Vertical then horizontal: merge the two columns, then merge column results.

XOR is associative and commutative, so both paths must reconstruct the same
output. All 256 selector requests are checked against the basis reference.

Per request: four shared local partials cost 32 bytes; the selected route has
two route-specific first-level intermediate states (16 bytes); the shared
basis is 64 bytes. Both routes have three logical dependency layers.

This tests route equivalence and reuse, not physical latency improvement.
Real network performance still depends on placement, link traffic, fan-out,
contention and actual parallel execution. The eight basis masks generate a
256-member structured GF(2) subspace, not arbitrary 64-bit matrices.
