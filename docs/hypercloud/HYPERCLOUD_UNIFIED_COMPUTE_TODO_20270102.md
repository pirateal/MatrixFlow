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
- [x] Integrate existing sequential-scan and dependent pointer-chase diagnostics (`experiments/cache/cache_workset_bench.c`) into the unified cross-architecture workflow; new run pending.
- [ ] Capture compiler vectorization reports and inspect generated code.
- [ ] Add SIMD only after runtime feature detection.
- [ ] Record hardware counters only when unprivileged access is available.

## Priority 2 — MatrixFlow fabric
- [x] Re-ran exhaustive FP4 SIMD correctness tests: 65,536 byte-pairs per backend passed on both architectures (x86 scalar/AVX2/AVX-512; ARM scalar/NEON/SVE).
- [x] Re-ran MatrixFlow Cache Compute Engine across five profiles through 64 MiB input arrays; report validators passed on x86-64 and ARM64.
- [ ] Compare scalar, runtime-selected SIMD and fused/blocked FP4 kernels.
- [x] Implement exact integer three-tensor contraction with independent direct reference and both contraction orders; cross-architecture workflow validation pending.
- [x] Tensor contraction lab reports dimensions, estimated FLOPs, timings and checksum; run qualification pending.
- [ ] Describe software execution accurately; do not claim physical FPGA execution or clock-cycle elimination.

## Priority 3 — CPU AI qualification
- [ ] Inspect existing HyperCloud AI workflow and model manifest before adding dependencies.
- [ ] Run a small model with explicit CPU-only backend selection.
- [ ] Record model, quantization, context, threads, RAM, prompt/decode tokens/s and peak memory.
- [ ] Verify GPU/CUDA is not used.
- [ ] Compare host and guest only under matched conditions.

## Priority 4 — compiler and kernel factory
- [x] Prototype a C ABI descriptor contract for statically linked kernels.
- [ ] Compare baseline and optimized compiler flags.
- [ ] Capture vectorization diagnostics.
- [x] Implement allowlisted precompiled `add_u32` registry with metadata-based scalar/unrolled selection; cross-architecture qualification pending.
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

## Repeatability evidence — run 53170425317

- [x] Six independent allocations completed successfully: three x86-64 and three ARM64.
- [x] All five working-set profiles, all four MCCE strategies and all intermediate/final checksums matched across all six allocations.
- [x] Aggregate report: [GitHub Actions run 53170425317](https://github.com/pirateal/MatrixFlow/actions/runs/53170425317); artifact: `matrixflow-mcce-repeatability-summary`.
- x86 allocations included AMD EPYC 9V74, 9V45 and 7763 with AVX-512/AVX2 dispatch. ARM allocations included Neoverse-N2 and Neoverse-V3 with SVE dispatch.
- Median 4D-lattice D/A speedups across the three allocations:
  - x86-64: 1 MiB 1.018x; 4 MiB 1.091x (range 1.017–1.119x); 16 MiB 1.165x (1.045–1.189x); 64 MiB 1.062x (1.056–1.228x).
  - ARM64: 1 MiB 1.050x (range 0.978–1.125x); 4 MiB 1.006x; 16 MiB 1.008x; 64 MiB 1.010x (1.006–1.041x).
- Interpretation: the 4D lattice has a repeatable positive signal for larger x86-64 working sets; ARM64 shows small gains, with the 64 MiB profile positive across all three allocations. Cache-blocking alone and fusion alone do not show a consistent win. Keep the layouts selectable; do not make the lattice a universal default yet.
- The six allocations are an initial repeatability sample. CPU models, cache capacities and ISA backends differ between allocations, so the results are per-architecture engineering evidence, not a controlled x86-versus-ARM comparison.

## Second repeatability campaign — run 53170472501

- [x] A second independent six-allocation campaign completed successfully, including checksum validation and aggregate report: [GitHub Actions run 53170472501](https://github.com/pirateal/MatrixFlow/actions/runs/53170472501).
- x86-64 4D-lattice D/A median speedups: 1 MiB 1.122x; 4 MiB 1.169x (range 1.047–1.174x); 16 MiB 1.151x (1.120–1.229x); 64 MiB 1.163x (1.152–1.167x). The 4 MiB and larger profiles showed a consistent positive signal across all three allocations.
- ARM64 D/A: 4 MiB 1.010x (range 1.001–1.012x) and 64 MiB 1.025x (1.020–1.026x); smaller profiles were neutral or slightly slower. This remains a modest architecture-specific effect.
- Combined interpretation from two separate campaigns: the 4D layout is now a strong candidate for larger x86-64 working sets, but it is not a universal default. ARM64 benefits are smaller and workload/working-set dependent. Preserve selectable execution strategies and continue testing on additional tensor and logic workloads.

## New kernel-lab extensions — run pending

- Added `experiments/hypercloud/kernel_lab/tensor_contraction_lab.c`: exact integer (A[m,k]B[k,n]C[n,p]) contraction, independent direct reference, left/right association comparison, cost estimates and median timings. Workflow cases intentionally exercise both cheaper contraction orders.
- Added `experiments/cache/cache_workset_bench.c` to the unified workflow for sequential scan bandwidth and dependent pointer-chase latency at 13 working-set sizes (4 KiB–16 MiB).
- Added a bounded C ABI kernel registry (`matrixflow_kernel_registry.h/.c`) with statically linked implementations only; no runtime code generation or arbitrary JIT. A correctness test verifies small/large selection, modulo-2^32 addition and unknown-operation rejection.
- Added compiler vectorization report, assembly output, compiler version and native disassembly to the workflow artifacts.
- Cross-architecture workflow run for these additions is pending: [latest kernel lab](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-hypercloud-unified-kernel-lab.yml).

## Remaining high-value work
- [ ] Add an independent tensor-contraction workload and compare contraction order/layouts.
- [ ] Add memory bandwidth, latency and pointer-chase tests with repeatability.
- [ ] Inspect compiler vectorization reports and generated assembly for the GEMM kernels.
- [ ] Prototype kernel registry and safe precompiled-kernel selection before attempting arbitrary JIT execution.
- [ ] Qualify a small CPU-only AI inference model with explicit CPU backend and measured memory/tokens per second.
- [ ] Compare host-native and QEMU guest compute when QEMU is installed; current hosted runner inventory shows KVM unavailable and QEMU absent in the kernel-lab jobs.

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
