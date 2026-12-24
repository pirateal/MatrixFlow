# Pass 23 — Exact event-driven sparse updates on a 4D FP4 lattice

## Hypothesis

A lattice may be able to propagate a localized change through only the affected dependency frontier, rather than recomputing the difference across every tile. This is a concrete route toward event-driven execution: work is triggered by changed data and dependency propagation.

## Update rule

Let a reference system evolve under input u, and a perturbed system under input u'. Both start from the same state.

For each synchronous iteration:
1. Advance the reference/background lattice for every tile.
2. Recompute the perturbed candidate only for tiles marked dirty, using the candidate's changed neighbourhood and input.
3. For tiles not marked dirty, reuse the already-computed reference/background next state.
4. Compare candidate and reference tile states. Mark a tile dirty for the next iteration if its input changed, its own state differs, or one of its eight neighbouring tile states differs.

The dependency rule is conservative. It may recalculate tiles whose outputs ultimately remain unchanged, but it must not skip a tile whose next output could differ. The final candidate is compared byte-for-byte against a complete full recomputation using the perturbed input.

## Important interpretation

This is an exact delta-propagation experiment relative to a known background trajectory. The background trajectory is still advanced. The reported sparse work count measures only the additional perturbed-tile calculations; it is not a count of all work required to evolve the complete system, and it is not evidence of a standalone speedup over full recomputation.

This is not asynchronous hardware yet. The reference semantics remain synchronous iterations; the experiment determines which tile updates are needed to propagate a localized difference. A later design can explore asynchronous event scheduling and whether a persistent background trajectory can be shared efficiently.

## Results — GitHub Actions CPU reference

- Workflow: [Pass 23 validation](https://github.com/actions/runs/51557664692)
- Exact final-state match against complete recomputation: true.
- Grid: 12×12×12×12 = 20,736 tiles.
- Nodes: 1,327,104.
- Iterations: 8.
- Changed input tiles: 1.
- Perturbed candidate tile-iterations: 1,891.
- Full perturbed tile-iterations: 165,888.
- Additional perturbed work fraction: 1.1399% (98.8601% fewer additional candidate tile calculations).

The background trajectory is not included in that percentage. The benchmark does not report a speedup. Queue/dependency overhead, background-state availability, and memory traffic still need a same-process timed comparison before judging practical benefit.
