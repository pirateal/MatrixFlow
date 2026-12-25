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
| F-007 | P1 | Add spatial distributions (clustered, evenly spaced, random) to queue/scan comparison | Newly automated; first campaign pending | 15 matched-density pattern jobs, exact queue/scan/full comparison, setup-aware timings |
| F-008 | P1 | Compare full recompute, scan-delta, queue-delta, and adaptive policy with background/setup accounting | Extended in spatial campaign; first results pending | Background build and queue-index setup reported separately; delta-only and end-to-end estimates retained |
| F-009 | P1 | Explore unequal outer lattice dimensions and local tile shapes; include linear/nonlinear interaction variants | Newly automated; first campaign pending | Exact GF(16) factorization over unequal 2D–5D outer axes, local shapes, and nonlinear cross-axis gate |
| F-010 | P1 | Explore 2D→3D→4D→higher-dimensional tensor layouts and alternative traversal schedules | Extended with 2D–5D GF(16) sweep | 8D/12D/16D/20D structured tensor orders, non-symmetric input/output shapes, exact oracle, and timing records |
| F-011 | P1 | Extend FP4/FP8 and GF(16) packed arithmetic comparisons | Partial | Scalar oracle, packed implementation, randomized and directed tests |
| F-012 | P1 | CPU MoE/NPU integration and bounded model/fabric workloads | Automated smoke path | CPU tests and benchmark artifacts; no GPU claims |
| F-013 | P2 | RTL arbiter/ALU synthesis matrix and architectural completion equivalence | Separate project lane | Yosys/available synthesis reports, area/delay, reference equivalence |
| F-014 | P2 | Cache, alignment, vectorization, compiler and thread-count sweeps | Partial | GCC/MSVC records, cache-size working sets, stable repeated gains |
| F-015 | P2 | CUDA kernels and GPU-vs-CPU comparison | Blocked on GPU runner | Self-hosted NVIDIA runner, correctness first, device metadata |
| F-016 | P2 | Generate a consolidated report with pass/fail, candidate rankings, missing artifacts and next experiments | Automated baseline | Aggregate report covers every lane and links each artifact |

## Current factory wave

The queue/scan controller is a configurable research policy, not a production default. The new matrix sweeps dirty counts 48, 64, 80, 96 and 128 against queue cutoffs 48, 64, 80, 96 and 112. Each run computes scan, queue and selected outputs, checks all against the full reference, and records the selected engine and regret relative to the faster of the two measured engines.

The initial policy uses a fixed threshold solely to make the threshold sweep measurable. It is not assumed to be optimal. The follow-up is to test a conservative deadband or cost model and include any calibration overhead in the total.

The next campaign adds 15 queue/scan spatial cases (three deterministic layouts × five densities) and four unequal-dimensional GF(16) jobs (2D through 5D outer lattices). The spatial candidate checks queue, scan and full recomputation for exact equality. Its queue timing includes dependent-index construction; the shared background build is measured separately so incremental and estimated end-to-end costs can both be inspected. The dimensional sweep constructs a structured FP4/GF(16) tensor from a shared basis and interaction core, then checks dense materialized execution against factorized contraction in both a linear mode and a nonlinear cross-axis input-gate mode. These are research lanes; neither changes a production default.

## Definition of done for a research item

- The implementation compiles on the intended runner.
- Directed and deterministic randomized exactness checks pass.
- Benchmark output is retained as an artifact.
- The report records shape, compiler, runner, parameters, repeats and timing boundaries.
- Results are compared across more than one relevant workload point.
- The item is marked complete only when its completion evidence exists; otherwise it stays pending.

## Next-wave selection

After the queue/scan threshold and spatial matrices complete, the factory should prioritise controller regret/deadband and calibration stability, end-to-end cost accounting, deeper unequal-dimensional interaction variants, and FP4/FP8 packed arithmetic. RTL synthesis remains a separate toolchain lane; CUDA remains blocked on a self-hosted NVIDIA runner.
