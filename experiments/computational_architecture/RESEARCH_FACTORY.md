# MatrixFlow Research Factory

The Research Factory is the parallel campaign entry point for CPU-first MatrixFlow development.

Workflow: [MatrixFlow Research Factory](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-research-factory.yml)  
Workflow file: `.github/workflows/matrixflow-research-factory.yml`

## Why this exists

The earlier pass-by-pass approach serialised experiments and spent much of the development cycle waiting for one benchmark before starting another. The factory fans independent work out across GitHub-hosted runners and reunites the evidence as one artifact.

It is deliberately a research harness, not a replacement for correctness gates or a mechanism that automatically promotes experimental kernels into production.

## Campaign lanes

| Lane | Execution | Purpose |
|---|---|---|
| Core correctness | Ubuntu CPU | Existing computational-architecture unit suite and representative algebra, weighted 4D, packed end-to-end and matrix-multiplier checks |
| FP4 size sweep | Six parallel Ubuntu jobs | Pass64 calculated-residue vs precomputed-residue benchmark at 8, 12, 16, 20, 22 and 24 tiles per axis |
| Queue-delta density sweep | Nine parallel Ubuntu jobs | Compare exact queue, scan-delta and full recomputation at 1, 8, 32, 48, 64, 80, 96, 128 and 512 changed tiles on a 12^4 tile lattice |
| Queue/scan controller sweep | 25 parallel Ubuntu jobs | Five dirty densities × five queue cutoffs; verifies queue, scan and selected policy against full reference and records policy regret |
| Queue/scan spatial-pattern sweep | 15 parallel Ubuntu jobs | Clustered, farthest-point even, and deterministic random source layouts × five matched densities; includes queue index setup and background build accounting |
| Unequal-dimensional GF(16) sweep | Four parallel Ubuntu jobs | 2D–5D outer lattice axes with independent unequal input/output and local shapes; dense vs factorized FP4/GF(16) execution, linear and nonlinear cross-axis variants |
| Adaptive controller | Ubuntu CPU | Sparse/dense, hysteresis, cost-aware and spatial-controller exactness suites |
| Windows portability | Windows/MSVC | Independent compile, smoke exactness and representative benchmark |
| MoE/NPU CPU | Ubuntu CPU, checked out from `mf-npu/olmoe-expert-v1` | FP4 reversible/GF16 lattice, adaptive/interaction/multiscale/unified-fabric tests and CPU expert smoke path |
| Aggregate | Ubuntu | Collects lane artifacts and writes a campaign report |

The six FP4 jobs, nine queue-delta density jobs, 25 queue/scan policy jobs, 15 spatial-pattern jobs and four unequal-dimensional jobs run independently with `fail-fast: false`, so one failed point does not erase useful results from the others. The workflow retains individual artifacts for 30 days and the aggregate report for 90 days.

## Launch

On GitHub, open **Actions → MatrixFlow Research Factory → Run workflow** on branch `mf-computational-architecture`.

Choose 7, 15 or 25 repeats. Keep the MoE/NPU CPU lane enabled for a whole-project campaign. A push to computational-architecture source files also launches the default campaign.

## Interpretation and guardrails

- Each lane reports its own pass/fail status. A green benchmark does not prove a performance improvement; compare medians and checksums.
- Exactness checks run before timed benchmark measurements.
- Hosted-runner CPU models and load vary. Use these results to shortlist candidates, then repeat on the target i5-10400 and RTX 3060 machine before claiming hardware-specific gains.
- The Windows runner is a separate compiler/platform check, not a directly controlled timing comparison with Ubuntu.
- CUDA is not assumed to be available on hosted runners. The NPU lane intentionally validates the CPU reference path.
- No result is automatically merged into the production kernel. Promote only a change that is exact, repeatable, and improves the target workload without unacceptable regressions.

## Factory expansion plan

The next factory wave is designed to increase independent experiments without making correctness dependent on benchmark success:

1. **Layout and schedule matrix:** run Morton ordering, compact connection schedules, topology/operator separation, and sparse-delta alternatives as separate jobs. Each candidate must pass its existing exactness test before timing.
2. **RTL synthesis:** add a Yosys lane for the arbiter/ALU RTL experiments, recording cell counts and timing estimates as synthesis proxies. Keep these separate from software CPU timings.
3. **Compiler/platform matrix:** retain GCC/Linux and MSVC/Windows as separate portability lanes; never compare their raw times as if they were the same machine.
4. **NPU CPU validation:** retain the independent MoE branch test path and extend it with bounded shape sweeps only after the smoke tests remain stable.
5. **CUDA:** use a self-hosted GPU runner for NVIDIA measurements. Hosted CPU runners cannot establish CUDA performance.

Each new lane must upload machine-readable records, include source revision and CPU/compiler metadata, and keep correctness checks separate from performance ranking. The aggregate identifies failed or skipped lanes and reports available timing and ratio fields instead of assuming one fixed timing-field name.

## Development rule

The factory is a research accelerator, not an automatic kernel promoter. A candidate advances only when its exactness checks pass, repeated runs show a stable improvement, and the target workload benefits. Hosted-runner winners are shortlisted for confirmation on the i5-10400/RTX 3060 system.

## First expanded campaign findings — run 51714370026

All 16 jobs passed, including the five layout/schedule candidates, six FP4 size points, core exactness, adaptive controller, Windows/MSVC, and CPU MoE/NPU validation.

The candidate records are useful architectural evidence, but not yet production decisions:

| Candidate | Exactness | Observed result | Interpretation |
|---|---:|---:|---|
| Morton tile ordering | Pass | 3.875 ms vs 3.610 ms row-major (0.932x) | Reject as a default at this tested size; Morton was slower |
| Compact 4D schedule | Pass | 3.745 ms vs 4.408 ms row-major (1.177x) | Promising; schedule build cost was 0.346 ms |
| Topology/operator separation | Pass | 4.511 ms vs 4.469 ms interleaved (0.991x) | Essentially neutral/slightly slower |
| Event-driven sparse update | Pass | 23.476 ms vs 310.663 ms full recomputation (13.23x) | Strong sparse-workload result; background trajectory is precomputed |
| Queue delta propagation | Pass | 28.117 ms vs 30.247 ms scan-delta; 15.20x vs full recomputation | Queue adds about 7.6% over scan-delta at 32 changed tiles |

These are hosted-runner observations at one principal workload point, not target-PC results. The sparse speedups compare against full recomputation while reusing a precomputed background trajectory; they must not be interpreted as free computation or a speedup over the entire baseline workload including background construction.

Run 51714370026 exposed a report-format bug: the aggregator expected `kernel_ms`, while candidates emit different timing keys. The workflow now enumerates numeric `*_ms` fields and ratio fields, and adds a five-point changed-input-density sweep for the queue implementation. That sweep will establish where queue bookkeeping wins, where scan-delta is competitive, and where sparse propagation should yield to full recomputation.

## Queue-delta density findings — run 51716559903

All 20 jobs passed, including the five original queue-density points and all other factory lanes. The density measurements (12^4 tiles, four iterations, seven repeats, exact output) were:

| Changed tiles | Scan delta (ms) | Queue delta (ms) | Scan / queue |
|---:|---:|---:|---:|
| 1 | 2.333 | 1.070 | 2.18x |
| 8 | 8.064 | 6.362 | 1.27x |
| 32 | 23.382 | 21.880 | 1.07x |
| 128 | 102.492 | 103.942 | 0.986x |
| 512 | 126.826 | 131.937 | 0.961x |

Queue propagation wins at 1, 8 and 32 changed tiles. Scan-based delta is slightly faster at 128 and 512. The crossover is therefore between 32 and 128 changed tiles for this workload. The queue's advantage falls as the event frontier grows; its bookkeeping is not universally beneficial.

Important measurement boundary: both delta timings receive a precomputed background trajectory. They are comparable to each other, but their ratios against `full_ms` do not represent an end-to-end speedup because background construction is outside the timed delta paths. Do not quote `full_over_queue` as a full-workload speedup without adding the background build cost.

Run 51717140962 refined the crossover with 48, 64, 80 and 96 changed tiles. The nine-point campaign completed all 25 jobs successfully, including Linux, Windows/MSVC, FP4, adaptive-controller and MoE/NPU CPU validation. Every queue-density point reported exact output equality.


## Refined queue-delta crossover — run 51717140962

All 25 jobs passed. The queue-density lane used a 12^4 tile lattice, four iterations and seven repeats per point. The measured results were:

| Changed tiles | Scan delta (ms) | Queue delta (ms) | Scan / queue |
|---:|---:|---:|---:|
| 1 | 4.092 | 1.699 | 2.408x |
| 8 | 7.583 | 6.172 | 1.229x |
| 32 | 24.130 | 22.648 | 1.065x |
| 48 | 32.781 | 31.487 | 1.041x |
| 64 | 41.359 | 40.324 | 1.026x |
| 80 | 50.093 | 48.913 | 1.024x |
| 96 | 59.415 | 58.950 | 1.008x |
| 128 | 83.361 | 83.563 | 0.998x |
| 512 | 150.049 | 153.602 | 0.977x |

Queue remains faster through 96 changed tiles in this run, but its margin has nearly disappeared by 96. Scan is marginally faster at 128 and clearly ahead at 512. The practical crossover region is therefore between 96 and 128 changed tiles for this workload. The small differences at 64–128 are within the range where hosted-runner noise and repeat-to-repeat variation matter; they do not justify a hard production threshold by themselves.

**Controller design implication:** use queue propagation in the clearly sparse region; prefer scan in the clearly dense region; treat the intermediate band as uncertain and use a conservative policy or a cost estimate with hysteresis. A candidate controller must measure its own decision overhead, verify output equality against both paths, and repeat the transition points before promotion. The existing controller unit tests passing establishes correctness of those tested policies, not that a particular density threshold is optimal. Also, Pass33's robust cost controller currently selects between sparse delta propagation and dense full recomputation; it does not yet select between Pass24's queue and scan delta engines. A separate queue-versus-scan policy and benchmark are required before claiming that the measured crossover is implemented adaptively.

All scan and queue delta timings reuse a precomputed background trajectory. They are fair for comparing the two delta algorithms, but neither is an end-to-end speedup against full recomputation unless background construction and controller/setup costs are included. Hosted-runner timings are shortlist evidence only; confirm on the target i5-10400 before making hardware-specific claims.

Other candidate conclusions remain unchanged: Morton ordering was slower, topology/operator separation was effectively neutral, compact 4D scheduling remains promising, and the event-driven sparse update shows a large benefit only when the precomputed-background boundary is respected.


## Factory backlog and automated queue/scan controller

The prioritized engineering backlog is maintained in [RESEARCH_FACTORY_BACKLOG.md](RESEARCH_FACTORY_BACKLOG.md). It records each work item, priority, automation state and the evidence required before marking it complete.

Pass35 adds a configurable queue-versus-scan policy experiment in `fp4_queue_scan_controller_4d.cpp`. The workflow sweeps five dirty densities (48, 64, 80, 96, 128) against five queue cutoffs (48, 64, 80, 96, 112), for 25 independent jobs. Each run:
- computes queue and scan outputs and checks both against the full recomputation reference;
- runs the selected policy and checks it against the same reference;
- includes queue dependency-table construction in the timed queue path;
- reports selected engine, queue/scan/adaptive timings, and regret relative to the faster measured engine.

The cutoff is an experimental parameter, not a production setting. This first pass is a static policy sweep; it does not yet implement a dynamic calibration/hysteresis policy. The next backlog items are spatial-pattern testing, end-to-end background/setup accounting, and a robust selector that can justify its calibration overhead.


## Spatial queue/scan and unequal-dimensional expansion

The next automated wave adds two independent research lanes:

- **Pass36 — queue/scan spatial distribution.** For matched dirty counts, deterministic clustered, farthest-point evenly distributed, and seeded-random sources are tested on the same 12^4 toroidal tile lattice. Queue, scan-delta, and full perturbed recomputation must produce exactly the same final state. The queue timing includes dependency-index construction. Background trajectory generation is measured separately; the report carries both incremental timings and background-plus-delta end-to-end estimates.
- **Pass37 — unequal-dimensional FP4/GF(16) cross-lattice.** Four jobs cover 2D, 3D, 4D, and 5D outer-axis families (corresponding to 8D, 12D, 16D, and 20D tensor orders when output/input outer and local axes are written explicitly). Each case uses different input/output outer shapes and local shapes. A shared basis plus interaction core builds a structured tensor over GF(16); dense materialized execution is checked bit-for-bit against factorized contraction. The nonlinear variant applies a GF(16) S-box and a cross-axis gate coupling outer and local input neighbours before projection. This proves equivalence for the generated structured operator, not arbitrary dense tensors or universal compression.

These lanes expand the automated backlog without promoting experimental code into the production path. First-run timing and exactness evidence will determine the next batch.
