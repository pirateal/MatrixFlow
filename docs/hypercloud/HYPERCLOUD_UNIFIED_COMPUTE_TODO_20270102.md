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
- [x] Record GCC 13.3.0 and exact compiler flags in the kernel-lab artifacts; capture vectorization reports and assembly.
- [x] Keep native kernel runs and full QEMU guest lifecycle qualification in separate workflows and reports.
- [ ] Detect KVM; do not require it. Record TCG when used.
- [x] Kernel and contraction experiments use repeated timed samples and median reporting; cache diagnostics use three repeats and medians.
- [ ] Keep x86-64 and ARM64 results separate unless conditions are controlled.

## Priority 1 — native kernel laboratory
- [x] Build a portable C11 correctness-first GEMM microbenchmark (`experiments/hypercloud/kernel_lab/gemm_kernel_lab.c`).
- [x] Compare scalar reference and cache-blocked implementations on identical deterministic inputs; all checksums matched for 128/256/512 matrices and 16/32/64 tiles.
- [x] GEMM, tensor contraction and kernel registry validate exact output equality/checksums before accepting results.
- [x] Initial 128/256/512 matrix and 16/32/64 tile sweep completed on x86-64 and ARM64; larger cache/RAM working-set sweeps remain open.
- [x] Integrate existing sequential-scan and dependent pointer-chase diagnostics (`experiments/cache/cache_workset_bench.c`) into the unified cross-architecture workflow; new run pending.
- [ ] Capture compiler vectorization reports and inspect generated code.
- [x] Existing MatrixFlow FP4 SIMD paths use runtime feature detection; compiler-generated GEMM vectorization is captured separately.
- [ ] Record hardware counters only when unprivileged access is available.

## Priority 2 — MatrixFlow fabric
- [x] Re-ran exhaustive FP4 SIMD correctness tests: 65,536 byte-pairs per backend passed on both architectures (x86 scalar/AVX2/AVX-512; ARM scalar/NEON/SVE).
- [x] Re-ran MatrixFlow Cache Compute Engine across five profiles through 64 MiB input arrays; report validators passed on x86-64 and ARM64.
- [ ] Extend FP4 comparison to per-backend scalar/SIMD/fused/blocked timing (correctness qualification already passes).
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

## New kernel-lab extensions — run 53173766379

- Added `experiments/hypercloud/kernel_lab/tensor_contraction_lab.c`: exact integer (A[m,k]B[k,n]C[n,p]) contraction, independent direct reference, left/right association comparison, cost estimates and median timings. Workflow cases intentionally exercise both cheaper contraction orders.
- Added `experiments/cache/cache_workset_bench.c` to the unified workflow for sequential scan bandwidth and dependent pointer-chase latency at 13 working-set sizes (4 KiB–16 MiB).
- Added a bounded C ABI kernel registry (`matrixflow_kernel_registry.h/.c`) with statically linked implementations only; no runtime code generation or arbitrary JIT. A correctness test verifies small/large selection, modulo-2^32 addition and unknown-operation rejection.
- Added compiler vectorization report, assembly output, compiler version and native disassembly to the workflow artifacts.
- [x] Tensor planner, kernel registry, FP4 backend benchmarks, compiler reports and both architecture test suites passed in [run 53173766379](https://github.com/pirateal/MatrixFlow/actions/runs/53173766379).

## Extended kernel and memory qualification — run 53171341305

- [x] Cross-architecture kernel lab passed on x86-64 and ARM64: [GitHub Actions run 53171341305](https://github.com/pirateal/MatrixFlow/actions/runs/53171341305).
- [x] 171 HyperCloud tests and 39 HardwarePool tests passed on each architecture in this run.
- [x] Exact tensor contraction tests selected the lower-cost association in both deliberately asymmetric cases. For dimensions [64,16,64,16], right association estimated 65,536 FLOPs versus 262,144 and measured 22.2 us vs 74.6 us on x86-64, 13.8 us vs 53.9 us on ARM64. For [16,64,16,64], left association estimated 65,536 vs 262,144 and measured 18.7 us vs 64.3 us on x86-64, 13.6 us vs 52.7 us on ARM64. Both associations matched an independent direct integer reference exactly. These are small-kernel samples, not general tensor-library speedups.
- [x] Sequential scan and dependent pointer-chase diagnostics passed at 13 working-set sizes from 4 KiB to 16 MiB. Initial one-allocation measurements:
  - x86-64 sequential scan: approximately 32.4–34.4 GB/s; dependent-load latency increased from 1.8 ns at 4–32 KiB to 27.9 ns at 16 MiB.
  - ARM64 sequential scan: approximately 12.2–14.5 GB/s; dependent-load latency increased from 1.5 ns at 4–64 KiB to 107.1 ns at 16 MiB.
  - Treat these as preliminary virtualized-runner diagnostics, not calibrated DRAM bandwidth or absolute hardware latency. Repeatability and frequency/NUMA controls remain open.
- [x] Bounded C ABI kernel registry passed on both architectures: scalar implementation for ARM64 and small arrays, x86 unrolled candidate only from 1,048,576 elements, exact modulo-2^32 output checks and rejection of unknown operations. The registry only selects statically linked functions; it does not JIT or execute downloaded code.
- [x] GCC 13.3.0 vectorization reports and generated assembly captured on both architectures. GEMM inner loops vectorized using 32-byte vectors on x86-64 and variable-length vectors on ARM64.
- [x] Full QEMU VM lifecycle qualification passed again on x86-64 and ARM64: [GitHub Actions run 53171341365](https://github.com/pirateal/MatrixFlow/actions/runs/53171341365).
- [x] CPU-only Qwen2.5-0.5B GGUF inference workflow passed on x86-64 and ARM64; see runs 53172610275 and 53173415299 below.

## Tensor planner, SIMD and CPU inference milestones

- [x] Dynamic-programming dense tensor/matrix-chain planner implemented and qualified on both architectures in [run 53173766379](https://github.com/pirateal/MatrixFlow/actions/runs/53173766379). It reproduces the classic six-matrix reference cost of 15,125 multiply-accumulates (30,250 estimated FLOPs), with an explicit parenthesization. Short chains are cross-checked against exhaustive search.
- [x] Three-tensor exact integer contraction benchmark and independent reference remain green on both architectures. The planner currently handles dense chains, not arbitrary tensor-network hypergraphs.
- [x] CPU-only Qwen2.5-0.5B-Instruct Q4_K_M inference passed on x86-64 and ARM64 in [run 53172610275](https://github.com/pirateal/MatrixFlow/actions/runs/53172610275); report-format validation also passed in [run 53173415299](https://github.com/pirateal/MatrixFlow/actions/runs/53173415299).
  - Model revision: `bartowski/Qwen2.5-0.5B-Instruct-GGUF@41ba88dbac95fed2528c92514c131d73eb5a174b`.
  - GGUF SHA-256: `6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653`; size 397,808,192 bytes.
  - x86-64 Xeon Platinum 8573C: 49.4 generated tokens/s, peak RSS 507,176 KiB.
  - ARM64 Neoverse-N2 runner: 75.1 generated tokens/s, peak RSS 686,544 KiB.
  - One measured sample per architecture so far; these are not a controlled cross-CPU comparison. The build explicitly disabled CUDA, HIP, Vulkan, OpenCL, SYCL and Metal, and confirmed the CPU backend was included.
- [x] FP4 backend throughput measurements and per-backend checksum equality passed in [run 53173766379](https://github.com/pirateal/MatrixFlow/actions/runs/53173766379):
  - x86-64 at 4 KiB: scalar 1.57 Gops/s, AVX2 56.0, AVX-512 124.0; at 16 MiB: scalar 1.55, AVX2 23.8, AVX-512 25.9.
  - ARM64 at 4 KiB: scalar 1.86 Gops/s, NEON 12.0, SVE 12.1; at 16 MiB: scalar 1.82, NEON 11.1, SVE 10.7.
- [x] Kernel registry selection is conservative and evidence-based: scalar remains selected for ARM64 and small x86 arrays; the unrolled x86 candidate is selected only at 1,048,576 elements and above. The benchmark showed small/noisy gains, so it remains experimental rather than being promoted as a universal speedup.
- [x] Full HyperCloud virtualization qualification passed again on the latest complete baseline: [run 53173766371](https://github.com/pirateal/MatrixFlow/actions/runs/53173766371).

- [ ] Authenticated four-worker TUN overlay plus distributed lattice qualification: branch-scoped workflow added; the latest one-generation attempt is running at [run 53173922093](https://github.com/pirateal/MatrixFlow/actions/runs/53173922093). Earlier attempts exposed source-attribution and lifecycle/rejoin issues; do not mark the network milestone complete until the one-generation run reports all four peers and lattice completion.

## Memory repeatability qualification — run 53174323263

- [x] Three independent x86-64 and three independent ARM64 allocations completed, each with three internal timing repetitions and full-cycle pointer validation: [GitHub Actions run 53174323263](https://github.com/pirateal/MatrixFlow/actions/runs/53174323263).
- [x] Cross-allocation checksums matched for all 13 working sets from 4 KiB to 16 MiB.
- [x] Aggregate report artifact: `hypercloud-memory-repeatability-summary`.
- x86-64 median dependent-load latency: 1.15 ns at 4–16 KiB, 1.91 ns at 64 KiB, 4.88 ns at 1 MiB, and 12.81 ns at 16 MiB. The 16 MiB allocation range was 12.66–28.97 ns, demonstrating meaningful host/noisy-neighbor variability.
- x86-64 sequential scan bandwidth: about 39.6 GB/s at 4 KiB working set and 34.7 GB/s at 16 MiB; the 16 MiB allocation range was 20.69–35.27 GB/s.
- ARM64 median dependent-load latency: about 1.47 ns at 4–64 KiB, 9.11 ns at 1 MiB, and 45.45 ns at 16 MiB; 16 MiB allocation range 44.29–126.08 ns.
- ARM64 sequential scan bandwidth: about 14.56 GB/s at 4 KiB and 13.20 GB/s at 16 MiB; 16 MiB allocation range 12.10–13.21 GB/s.
- Interpretation: the cache working-set transitions are visible and the allocation-to-allocation spread is material, especially for large pointer-chase sets. These are virtualized runner diagnostics, not calibrated physical memory specifications.

## Native versus QEMU guest compute — run 53174778017

- [x] Built the same statically linked, baseline-ISA 64×64 INT64 GEMM benchmark for host and guest. The initramfs guest executed 50 repetitions (26,214,400 estimated operations); native and guest checksums matched exactly on both architectures.
- [x] x86-64: native 6.385 Gops/s (4.106 ms); QEMU TCG guest 0.169 Gops/s (155.432 ms), approximately 37.86× slower.
- [x] ARM64: native 6.029 Gops/s (4.348 ms); QEMU TCG guest 0.639 Gops/s (40.996 ms), approximately 9.43× slower.
- [x] Both guests booted through the queued VM create command and stopped through the durable VM stop command; serial logs and JSON benchmark reports are retained in [run 53174778017](https://github.com/pirateal/MatrixFlow/actions/runs/53174778017).
- Interpretation: TCG guest execution is functionally correct but substantially slower than native execution. This does not test KVM; hosted runners report no usable `/dev/kvm`. A KVM comparison requires a host that exposes hardware virtualization.

## Remaining high-value work
- [x] Add exact three-tensor contraction-order tests and a dynamic-programming dense matrix-chain planner; cross-architecture tests pass.
- [x] Add six-allocation memory bandwidth and dependent pointer-chase repeatability tests across x86-64 and ARM64.
- [x] Capture GCC vectorization reports, generated assembly and native disassembly for both architectures.
- [x] Prototype a bounded C ABI registry and measured precompiled-kernel selection; no arbitrary JIT or downloaded code execution.
- [x] Qualify CPU-only Qwen2.5-0.5B Q4_K_M inference on x86-64 and ARM64 with accelerator backends disabled; record memory and generation throughput.
- [x] Compare identical host-native and QEMU TCG guest compute workloads on x86-64 and ARM64. KVM remains unavailable on hosted runners; these are TCG emulation measurements.

## Deliverables
- Hardware inventory per architecture.
- Native kernel benchmark JSON and validation output.
- MatrixFlow FP4/cache-compute reports.
- CPU-only Qwen2.5-0.5B inference report with model revision, SHA-256, tokens/s and peak RSS.
- VM lifecycle/recovery qualification report.
- Campaign summary with pass/fail/blocked status and artifact links.

## Evidence rules
- Correctness is a hard gate before performance claims.
- Report medians and dispersion, not only the fastest run.
- Include exact compiler flags, CPU model, architecture and working-set size.
- Distinguish measured values, estimates and unavailable counters.
- No fabricated speedups or hardware capabilities.
- No changes to `main`, no merge, no secret exposure.
