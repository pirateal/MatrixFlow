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
- [x] Record OS, kernel, architecture, CPU model where exposed, core visibility, CPU flags, RAM, NUMA/cache topology and virtualization permissions (initial x86-64/ARM64 inventory captured; KVM unavailable on both hosted runners).
- [ ] Record compiler versions and exact flags.
- [ ] Separate native-host execution from QEMU guest execution.
- [ ] Detect KVM; do not require it. Record TCG when used.
- [ ] Capture at least three timed repetitions; report median and spread.
- [ ] Keep x86-64 and ARM64 results separate unless conditions are controlled.

## Priority 1 — native kernel laboratory
- [x] Build a portable C11 correctness-first GEMM microbenchmark (`experiments/hypercloud/kernel_lab/gemm_kernel_lab.c`).
- [x] Compare scalar reference and cache-blocked implementations on identical deterministic inputs; all checksums matched for 128/256/512 matrices and 16/32/64 tiles.
- [ ] Verify exact checksums before reporting speedup.
- [x] Initial 128/256/512 matrix and 16/32/64 tile sweep completed on x86-64 and ARM64; larger cache/RAM working-set sweeps remain open.
- [ ] Add memory bandwidth/latency, sequential scan and pointer-chase diagnostics.
- [ ] Capture compiler vectorization reports and inspect generated code.
- [ ] Add SIMD only after runtime feature detection.
- [ ] Record hardware counters only when unprivileged access is available.

## Priority 2 — MatrixFlow fabric
- [x] Re-ran exhaustive FP4 SIMD correctness tests: 65,536 byte-pairs per backend passed on both architectures (x86 scalar/AVX2/AVX-512; ARM scalar/NEON/SVE).
- [x] Re-ran MatrixFlow Cache Compute Engine across five profiles through 64 MiB input arrays; report validators passed on x86-64 and ARM64.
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
- [x] Existing HyperCloud full virtualization qualification passed on x86-64 and ARM64 during this campaign; continue targeted recovery/failure drills.
- [ ] Re-run authenticated worker campaign after verifying workflow branch/ref assumptions.
- [ ] Compare one worker and multiple workers, including transfer/serialization overhead.
- [ ] Test worker loss, lease expiry, checkpoint integrity and recovery.
- [ ] Distinguish simulated control-plane tests from real remote CPU execution.
- [ ] Preserve architecture-specific reports.

## Initial campaign evidence — run 53170082719

- [x] Cross-architecture native kernel lab completed successfully: [GitHub Actions run 53170082719](https://github.com/pirateal/MatrixFlow/actions/runs/53170082719).
- x86-64 runner: 4 logical CPUs, about 15.6 GiB RAM, AMD EPYC 9V45 96-Core Processor, visible L1 data 48 KiB, L2 1 MiB and L3 32 MiB; /dev/kvm unavailable.
- ARM64 runner: 4 logical CPUs, about 15.6 GiB RAM, visible L1 data 64 KiB, L2 3 MiB and L3 96 MiB; /dev/kvm unavailable. CPU model string was not identified by the initial inventory pattern.
- Native GEMM: all 128/256/512 sizes and 16/32/64 tiles returned exact matching checksums. Initial native-optimized 512x512 best results: x86-64 tile 64 about 21.62 GOPS; ARM64 tile 64 about 6.33 GOPS. These are short-run measurements, not controlled cross-vendor comparisons or stable speedup claims.
- FP4: 65,536 exhaustive byte pairs per backend passed on each architecture.
- MCCE: all five working-set profiles through 64 MiB passed validation on both architectures.
- Unit tests: 171 HyperCloud tests and 39 HardwarePool tests passed on each architecture.
- Artifacts: `hypercloud-kernel-lab-x86-64` and `hypercloud-kernel-lab-ARM64`, retained for 30 days.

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
