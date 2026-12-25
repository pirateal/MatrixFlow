# MatrixFlow Research Factory — engineering backlog

This is the factory's execution queue. Items are ordered by dependency and value. The aim is to let independent CPU experiments run in parallel, retain exactness gates, and use measured evidence to choose the next work. A green workflow is not a performance claim.

## Operating rules

1. Every candidate starts with a reference implementation and an exactness test.
2. Every benchmark emits machine-readable JSON with source revision, shape, parameters, repeats, timings, and checksum/exactness status.
3. Compare like with like. Report setup, background construction, calibration, and controller overhead separately and include them in end-to-end totals where appropriate.
4. Sweep dimensions and workload patterns; do not generalise from one symmetric shape or one dirty-tile count.
5. Run independent candidates in parallel with fail-fast disabled. Keep each result artifact even if another candidate fails.
6. Do not alter production defaults automatically. A candidate needs exactness, repeated gains, and no unacceptable regression.
7. Hosted runners shortlist candidates. Hardware claims require a repeat on the target i5-10400 and, separately, the RTX 3060/CUDA path.

## Backlog

| ID | Priority | Work item | Current state | Completion evidence |
|---|---|---|---|---|
| F-001 | P0 | Core algebra, lattice, packed-kernel and end-to-end exactness | Automated | Core correctness lane green |
| F-002 | P0 | GCC/Linux and MSVC/Windows portability | Automated | Both platform lanes green |
| F-003 | P0 | FP4 residue/precompute sweep over tile sizes | Automated | All six size artifacts and exactness |
| F-004 | P0 | Queue-vs-scan density sweep | Automated | Nine density points, exact checksums |
| F-005 | P0 | Adaptive queue-vs-scan selector threshold sweep | Newly added | 25 combinations (five densities × five thresholds), both engines and selected output match full reference |
| F-006 | P1 | Quantify controller regret against the faster measured engine; select a conservative threshold with a deadband | Pending F-005 | Repeated threshold comparison; decision overhead included |
| F-007 | P1 | Add spatial distributions (clustered, evenly spaced, random) to queue/scan comparison | Pending | Exactness and timing at matched density for all patterns |
| F-008 | P1 | Compare full recompute, scan-delta, queue-delta, and adaptive policy with background/setup accounting | Partial | End-to-end totals plus clearly separated incremental timings |
| F-009 | P1 | Explore unequal outer lattice dimensions and local tile shapes; include linear/nonlinear interaction variants | Planned | Parameterized shape sweep, exact reference, machine-readable results |
| F-010 | P1 | Explore 2D→3D→4D→higher-dimensional tensor layouts and alternative traversal schedules | Partial | Multiple non-symmetric shapes; layout and schedule costs included |
| F-011 | P1 | Extend FP4/FP8 and GF(16) packed arithmetic comparisons | Partial | Scalar oracle, packed implementation, randomized and directed tests |
| F-012 | P1 | CPU MoE/NPU integration and bounded model/fabric workloads | Automated smoke path | CPU tests and benchmark artifacts; no GPU claims |
| F-013 | P2 | RTL arbiter/ALU synthesis matrix and architectural completion equivalence | Separate project lane | Yosys/available synthesis reports, area/delay, reference equivalence |
| F-014 | P2 | Cache, alignment, vectorization, compiler and thread-count sweeps | Partial | GCC/MSVC records, cache-size working sets, stable repeated gains |
| F-015 | P2 | CUDA kernels and GPU-vs-CPU comparison | Blocked on GPU runner | Self-hosted NVIDIA runner, correctness first, device metadata |
| F-016 | P2 | Generate a consolidated report with pass/fail, candidate rankings, missing artifacts and next experiments | Automated baseline | Aggregate report covers every lane and links each artifact |

## Current factory wave

The queue/scan controller is a configurable research policy, not a production default. The new matrix sweeps dirty counts 48, 64, 80, 96 and 128 against queue cutoffs 48, 64, 80, 96 and 112. Each run computes scan, queue and selected outputs, checks all against the full reference, and records the selected engine and regret relative to the faster of the two measured engines.

The initial policy uses a fixed threshold solely to make the threshold sweep measurable. It is not assumed to be optimal. The follow-up is to test a conservative deadband or cost model and include any calibration overhead in the total.

## Definition of done for a research item

- The implementation compiles on the intended runner.
- Directed and deterministic randomized exactness checks pass.
- Benchmark output is retained as an artifact.
- The report records shape, compiler, runner, parameters, repeats and timing boundaries.
- Results are compared across more than one relevant workload point.
- The item is marked complete only when its completion evidence exists; otherwise it stays pending.

## Next-wave selection

After the queue/scan matrix completes, the factory should prioritise the highest-value unresolved items in this order: controller regret/deadband, spatial density patterns, end-to-end cost accounting, unequal-dimensional layouts, and FP4/FP8 packed arithmetic. RTL and CUDA remain separate lanes because their toolchains and hardware requirements differ from hosted CPU runners.
