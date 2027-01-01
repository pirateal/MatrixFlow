# HyperCloud Unified Compute Campaign — 2027-01-02

Status: active planning and implementation on `matrixflow-hypercloud-virtualization-v1`.
Safety: do not modify or merge to `main`. CPU-only experiments. Do not assume KVM; detect it and use QEMU TCG where required. Preserve every report as a GitHub Actions artifact and commit only compact, reproducible summaries.

## Workstream directors

### Director A — Hardware and Kernel Engineering
Owns hardware inventory, native C11 kernels, cache/memory experiments, SIMD dispatch, JIT feasibility, profiling and benchmark repeatability.

### Director B — MatrixFlow and AI Engineering
Owns FP4 and multidimensional workloads, tensor contraction experiments, CPU-only inference qualification, distributed execution integration and correctness comparisons.

Both directors share the hardware profile, kernel interface, benchmark schema and evidence rules. These are workstream directories/ownership boundaries, not claims that separate autonomous agents or persistent VMs have been launched.

## Priority 0 — trustworthy baseline
- [ ] Record OS, kernel, architecture, CPU model, core visibility, CPU flags, RAM, NUMA, cache topology and virtualization permissions.
- [ ] Record compiler versions and exact flags.
- [ ] Separate native-host execution from QEMU guest execution.
- [ ] Detect KVM; do not require it. Record TCG when used.
- [ ] Capture at least three timed repetitions; report median and spread.
- [ ] Keep x86-64 and ARM64 results separate unless conditions are controlled.

## Priority 1 — native kernel laboratory
- [ ] Build a portable C11 correctness-first GEMM microbenchmark.
- [ ] Compare scalar reference and cache-blocked implementations on identical deterministic inputs.
- [ ] Verify exact checksums before reporting speedup.
- [ ] Sweep matrix sizes and tile sizes across cache- and RAM-resident working sets.
- [ ] Add memory bandwidth/latency, sequential scan and pointer-chase diagnostics.
- [ ] Capture compiler vectorization reports and inspect generated code.
- [ ] Add SIMD only after runtime feature detection.
- [ ] Record hardware counters only when unprivileged access is available.

## Priority 2 — MatrixFlow fabric
- [ ] Re-run exhaustive FP4 SIMD correctness tests.
- [ ] Re-run MatrixFlow Cache Compute Engine: flat, blocked, fused and 4D lattice.
- [ ] Compare scalar, runtime-selected SIMD and fused/blocked FP4 kernels.
- [ ] Add deterministic tensor contraction with independent reference.
- [ ] Measure data movement, working set and exact output equality.
- [ ] Describe software execution accurately; do not claim physical FPGA execution or clock-cycle elimination.

## Priority 3 — CPU AI qualification
- [ ] Inspect existing HyperCloud AI workflow and model manifest before adding dependencies.
- [ ] Run a small model with explicit CPU-only backend selection.
- [ ] Record model, quantization, context, threads, RAM, prompt/decode tokens/s and peak memory.
- [ ] Verify GPU/CUDA is not used.
- [ ] Compare host and guest only under matched conditions.

## Priority 4 — compiler and kernel factory
- [ ] Establish C ABI and kernel metadata contract.
- [ ] Compare baseline and optimized compiler flags.
- [ ] Capture vectorization diagnostics.
- [ ] Prototype a bounded kernel registry and safe precompiled-kernel selection.
- [ ] Evaluate LLVM/MLIR only when measurements identify a useful gap.
- [ ] Defer arbitrary JIT execution until isolation and validation are designed.

## Priority 5 — distributed and VM
- [ ] Re-run VM lifecycle, checkpoint and restore tests.
- [ ] Re-run authenticated worker campaign after verifying workflow branch/ref assumptions.
- [ ] Compare one worker and multiple workers, including transfer/serialization overhead.
- [ ] Test worker loss, lease expiry, checkpoint integrity and recovery.
- [ ] Distinguish simulated control-plane tests from real remote CPU execution.
- [ ] Preserve architecture-specific reports.

## Deliverables
- Hardware inventory per architecture.
- Native kernel benchmark JSON and validation output.
- MatrixFlow FP4/cache-compute reports.
- CPU AI inference report if dependencies/model availability permit.
- VM lifecycle/recovery qualification report.
- Campaign summary with pass/fail/blocked status and artifact links.

## Evidence rules
- Correctness is a hard gate before performance claims.
- Report medians and dispersion, not only the fastest run.
- Include exact compiler flags, CPU model, architecture and working-set size.
- Distinguish measured values, estimates and unavailable counters.
- No fabricated speedups or hardware capabilities.
- No changes to `main`, no merge, no secret exposure.
