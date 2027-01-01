# MatrixFlow HyperCloud MSBG CPU Demonstration

Date: 2027-01-01

## Objective

Reproduce the upstream MSBG (Multiresolution Sparse Block Grids) CPU demonstration on four independent Ubuntu 24.04 GitHub-hosted runners. This first pass validates buildability, bounded scientific workload execution, resource usage, and repeatability across runners. It does **not** claim that the upstream MSBG algorithm has been distributed across four machines.

## Upstream source

- Repository: https://github.com/tum-pbs/MSBG
- Pinned revision: captured by each runner in its artifact.
- License: Apache-2.0; upstream license is retained in each artifact.
- Research: Bernhard Braun, Jan Bender, Nils Thuerey, *Adaptive Phase-Field-FLIP for Very Large Scale Two-Phase Fluid Simulation* (SIGGRAPH 2025).
- Upstream dependencies: C++17-compatible GCC toolchain, oneTBB, libpng, libjpeg, zlib, X11-compatible rendering. The demo is run headlessly using Xvfb.

## Workload

The upstream `msbg_demo` bunny-of-bunnies example is run with:
- test case 1 (low-resolution base point cloud),
- effective volume resolution 256^3,
- base block size 16,
- four requested compute threads,
- 640x480 render output,
- five upstream mean-curvature PDE iterations.

The low-resolution input contains 8,171 base vertices. The demo constructs a quadratic instance set from the base points; the runtime reports 66,765,241 active particles. This is intentionally bounded for a standard hosted runner and is not the paper's 32,000-bunny / billion-particle scale demonstration.

## Runner matrix

Four independent Ubuntu 24.04 jobs execute the same configuration concurrently. Each captures:
- CPU model, effective cpuset, cgroup CPU quota, memory limit and free disk;
- exact upstream Git revision;
- compiler/build output;
- MSBG stage timings and particle/block counts;
- peak RSS and wall time from GNU time;
- generated visualization.

This is a four-runner replicated benchmark, not spatial domain decomposition. It establishes the baseline before designing any distributed partitioning or MatrixFlow-native data layout.

## Verified result — 2027-01-01

**Workflow run:** https://github.com/pirateal/MatrixFlow/actions/runs/53136380933  
**Branch:** `matrixflow-hypercloud-msbg-cpu-lab-v1`  
**Commit:** `59cafca8925a051f85060dd872f0c5f4bd21f53d`  
**Outcome:** 4/4 runner jobs succeeded; build, simulation, PDE smoothing, rendering and artifact upload all completed.

| Runner | CPU model | Particle splat | Wall time | Peak RSS |
|---|---|---:|---:|---:|
| 1 | Intel Xeon 6975P-C | 52.93 s | 55.13 s | ~1.06 GB |
| 2 | AMD EPYC 7763 | 62.90 s | 64.81 s | ~1.06 GB |
| 3 | AMD EPYC 7763 | 62.90 s | 64.83 s | ~1.06 GB |
| 4 | Intel Xeon Platinum 8573C | 70.15 s | 73.02 s | ~1.06 GB |

Common simulation results:
- 8,171 base points;
- 66,765,241 active particles;
- 477 of 4,096 sparse blocks active (11.65%);
- five mean-curvature PDE iterations completed;
- final 640x480 image produced on every runner;
- PDE stage: 0.02–0.03 seconds;
- rendering stage: 0.41–0.54 seconds.

The four rendered PNG files have the same SHA-256 digest:
`f7d7f911220b644239d4dd1553e5b68525d7aad7968981d57830529bd7cd3fe3`.
This confirms bit-identical final image output for this configuration across the four runner environments. It does not by itself establish bit-identical internal floating-point state or general determinism for other configurations.

The GNU time report shows approximately 1.06 GB maximum resident set size and 55–73 seconds elapsed wall time. The run log reports a maximum of four threads, with OMP=4 and TBB=2; measured CPU utilization averaged about 196%. Thread scaling has not yet been benchmarked, so no four-core speedup claim is made.

Artifacts `msbg-runner-1` through `msbg-runner-4` contain the upstream license, pinned revision, build and runtime logs, runner inventory, experiment configuration, summary, and rendered image. They expire on 2027-01-15.

## Acceptance criteria

1. Upstream source builds successfully without modifying upstream source. **Passed.**
2. Demo completes within 25 minutes under a headless display. **Passed on all four runners.**
3. Runtime log includes particle count, active blocks, particle splatting and PDE stage. **Passed.**
4. Output image is produced. **Passed on all four runners.**
5. Resource inventory and logs are uploaded. **Passed on all four runners.**

## Follow-up

1. Compare actual runner CPU quota/cpuset with the requested thread settings.
2. Repeat at resolutions 256 and 512 only if measured memory headroom permits.
3. Compare one, two and four threads on a single runner to measure thread scaling.
4. Explore partitioning independent spatial regions across MatrixFlow workers; do not label replicated runs as distributed simulation.
5. Test FP4/cache-local representations against the unmodified upstream reference, with numerical and image-difference validation.
6. Preserve the four Actions artifacts before their expiry if longer-term reproducibility is required.

## Status

**Baseline successfully reproduced on four independent GitHub-hosted CPU runners.** No MatrixFlow acceleration or distributed MSBG execution has yet been demonstrated; those remain follow-on experiments.
