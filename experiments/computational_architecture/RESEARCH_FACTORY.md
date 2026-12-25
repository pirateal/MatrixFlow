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
| Adaptive controller | Ubuntu CPU | Sparse/dense, hysteresis, cost-aware and spatial-controller exactness suites |
| Windows portability | Windows/MSVC | Independent compile, smoke exactness and representative benchmark |
| MoE/NPU CPU | Ubuntu CPU, checked out from `mf-npu/olmoe-expert-v1` | FP4 reversible/GF16 lattice, adaptive/interaction/multiscale/unified-fabric tests and CPU expert smoke path |
| Aggregate | Ubuntu | Collects lane artifacts and writes a campaign report |

The six FP4 jobs run independently with `fail-fast: false`, so one failed size does not erase useful results from the others. The workflow retains individual artifacts for 30 days and the aggregate report for 90 days.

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

## Next expansion

The next useful lanes are RTL/Yosys synthesis and a reproducible CUDA lane on a self-hosted GPU runner. These should be added as isolated jobs with their own exactness gates and artifacts, not mixed into CPU timing comparisons.
