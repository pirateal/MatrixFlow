# Pass 23 — Exact event-driven sparse updates on a 4D FP4 lattice

## Hypothesis

A lattice does not always need every tile recomputed on every update. If only a small set of input tiles changes, then only those tiles and the dependency frontier around state changes may need recalculation. This is a concrete route toward event-driven execution without a global clock: work is triggered by changed data and dependency propagation.

## Update rule

Let the reference system evolve under input (u), and the changed system under (u'=u+\Delta u) (the implementation uses four-bit XOR perturbations). Both start from the same state.

For each synchronous iteration:
1. Compute the reference next state for every tile.
2. Recompute the changed candidate only for tiles marked dirty.
3. Compare candidate and reference tile states.
4. Mark a tile dirty for the next iteration if its own input changed, its own state differs, or one of its eight neighbouring tile states differs.

The dependency rule is conservative: it may recompute tiles whose outputs ultimately remain unchanged, but it must not skip a tile whose next output could differ. Untouched candidate tiles retain their prior values, which equal the reference state by induction when none of their dependencies changed.

The final candidate is compared byte-for-byte against a complete full recomputation using the changed input.

## What this tests

- Exactness of dependency-based invalidation.
- How the dirty frontier expands through a nonlinear weighted 4D recurrence.
- Logical tile-iterations avoided for localized input changes.
- Whether a sparse/event-driven execution mode is worthwhile at different change densities.

This is not asynchronous hardware yet. The reference semantics remain synchronous iterations; the experiment determines which tile updates are necessary within each logical iteration. A later hardware design could schedule those updates as events.

## Results

Pending GitHub Actions. The default benchmark uses a 12×12×12×12 tile grid, 1,327,104 nodes, eight iterations, and one changed input tile. Reported work is tile-iterations recomputed, not wall-clock speedup. A sparse work count alone does not prove a faster implementation: queue management, dependency tracking, and memory locality must be included in a timed comparison.
