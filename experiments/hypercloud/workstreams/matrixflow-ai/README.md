# Director B — MatrixFlow and AI Engineering

Owns MatrixFlow computational structures and CPU-only AI qualification on HyperCloud.

## Responsibilities
- FP4 logic fabric and packed arithmetic correctness.
- MatrixFlow cache-blocked, fused and multidimensional layouts.
- Tensor contraction and structured workloads.
- CPU-only model inference and resource accounting.
- Integration with the authenticated MatrixFlow worker runtime.
- Cross-architecture correctness on x86-64 and ARM64.

## First execution sequence
1. Re-run exhaustive FP4 SIMD correctness tests.
2. Re-run MatrixFlow Cache Compute Engine and repeatability campaign.
3. Add deterministic tensor contraction/reference comparison.
4. Inspect the existing HyperCloud AI workflow and model manifest.
5. Qualify a small CPU-only inference workload if resources permit.
6. Compare distributed execution against single-worker execution, accounting for network overhead.

## Rules
- CPU-only; avoid CUDA and GPU backends.
- Use exact reference outputs and checksums.
- Distinguish FP4 logical representations from physical FP4 instructions.
- Distinguish local simulation from real distributed execution.
- Do not imply FPGA execution.
- Keep downloads and test durations bounded; preserve artifacts.
