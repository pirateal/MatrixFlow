# MatrixFlow Research Factory — engineering handoff

**Branch:** `matrixflow-research-factory-v1`  
**Evidence date:** 2026-12-26  
**Latest inspected branch evidence:** Research Factory [run #49](https://github.com/pirateal/MatrixFlow/actions/runs/51731206274) and [run #48](https://github.com/pirateal/MatrixFlow/actions/runs/51731180912) passed; run #47 failed. The larger coordinated run on `mf-computational-architecture`, [run #51](https://github.com/pirateal/MatrixFlow/actions/runs/51732926587), subsequently completed 100/100 jobs successfully.

## Status

- The factory is processing broad CPU-only experiment matrices, including FP4 4D residue sweeps, unequal FP4/GF16 lattices, queue/scan/spatial policies, adaptive sparse/dense control, HF weight/activation projections, MoE/NPU CPU validation and Windows MSVC checks.
- Run #51 uploaded `matrixflow-research-factory-report` (372 benchmark records) and individual experiment artifacts. The report was downloaded and inspected during this review.
- A prior core correctness failure in run #50 was followed by a successful core correctness job in run #51. Treat this as recovery evidence, not as proof that the root cause was fully isolated.
- No queued or in-progress jobs were reported in the inspected completed runs. Recent Petals/network experiments on a separate branch are not part of this factory's CPU correctness gate.

## Research interpretation

The run report contains meaningful candidate signals but mixed performance:
- Pass46 activation-conditioned input subspace had a median apply-only speedup of about 6.70x across 18 records (range 2.90–23.68x).
- Pass47 activation-weighted output SVD had a median apply-only speedup of about 4.57x across 18 records.
- Pass49 balanced activation-weighted output SVD had a median apply-only speedup of about 3.14x across 18 records.
- Pass41 factor+INT4 residual, Pass42 Tucker+INT4 residual, Pass43 cross-lattice shared/local bases and Pass45 rank refinement were mixed or generally slower at apply in this sample.
- These are apply-only ratios. Factor build, residual extraction, packing, cache storage and reconstruction must be included before claiming a real workload improvement. Pass38 queue/scan end-to-end accounting also shows that index/background construction can erase incremental-only gains.

See [Architecture Discovery protocol and findings](https://github.com/pirateal/MatrixFlow/blob/mf-computational-architecture/docs/MATRIXFLOW_ARCHITECTURE_DISCOVERY.md) for the promotion gates and next experiments.

## Next actions

1. Preserve the full raw benchmark records and artifacts; do not retain only best-case numbers.
2. Isolate and document the run #50 core-correctness failure from its job log before treating the #51 pass as a resolved defect.
3. Add paired end-to-end rows for baseline and candidate, including setup, apply, residual/reconstruction, memory footprint and bytes moved.
4. Prioritize Pass46/47 break-even reuse tests; require held-out activations and repeatability on another runner.
5. Keep failed, cancelled and unstable jobs visible in reports; do not automatically promote a candidate based on a green workflow alone.
6. Promote only reproducible workload-level wins; keep CPU v1 release acceptance separate from research completion.

## Links

- [Run #51 — 100/100 jobs successful](https://github.com/pirateal/MatrixFlow/actions/runs/51732926587)
- [Run #50 — prior run with one core correctness failure](https://github.com/pirateal/MatrixFlow/actions/runs/51732613885)
- [Run #49 — factory branch](https://github.com/pirateal/MatrixFlow/actions/runs/51731206274)
- [Run #47 — prior failed factory run](https://github.com/pirateal/MatrixFlow/actions/runs/51731164474)
- [Open factory PR #2](https://github.com/pirateal/MatrixFlow/pull/2)
