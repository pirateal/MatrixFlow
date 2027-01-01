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

The low-resolution input contains 8,171 base vertices. The demo constructs a quadratic instance set from the base points; the nominal particle allocation is therefore approximately 66.8 million particles. Actual active-particle count and memory consumption are read from the runtime logs. This is intentionally bounded for a standard hosted runner and is not the paper's 32,000-bunny / billion-particle scale demonstration.

## Runner matrix

Four independent Ubuntu 24.04 jobs execute the same deterministic configuration concurrently. Each captures:
- CPU model, effective cpuset, cgroup CPU quota, memory limit and free disk;
- exact upstream Git revision;
- compiler/build output;
- MSBG stage timings and particle/block counts;
- peak RSS and wall time from GNU time;
- generated visualization, if the upstream renderer produces it.

This is a four-runner replicated benchmark, not spatial domain decomposition. It establishes the baseline before designing any distributed partitioning or MatrixFlow-native data layout.

## Acceptance criteria

1. Upstream source builds successfully without modifying upstream source.
2. Demo completes within 25 minutes under a headless display.
3. Runtime log includes particle count, active blocks, particle splatting and PDE stage.
4. Output image is produced or the upstream render path is documented as unavailable.
5. Resource inventory and logs are uploaded even on failure.

## Follow-up

After the first successful run:
1. Compare actual runner CPU quota/cpuset with the requested four threads.
2. Repeat at resolutions 256 and 512 only if measured memory headroom permits.
3. Compare one, two and four threads on a single runner to measure thread scaling.
4. Explore partitioning independent spatial regions across MatrixFlow workers; do not label replicated runs as distributed simulation.
5. Only then test FP4/cache-local representations against the unmodified upstream reference.

## Status

Initial workflow created; results pending. No benchmark numbers are asserted until Actions artifacts and logs are inspected.
