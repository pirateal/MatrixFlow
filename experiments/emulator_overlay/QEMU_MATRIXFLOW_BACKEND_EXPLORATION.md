# MatrixFlow + QEMU TCG Backend Exploration

Date: 2027-01-01  
Branch: `matrixflow-qemu-tcg-backend-exploration-v1`  
Base: `matrixflow-three-architecture-lab`

## Objective

Explore adapting MatrixFlow as an execution backend beneath QEMU's existing x86 machine emulator. Do not build a second x86 emulator. Preserve QEMU's x86 frontend, architectural CPU state, device model, memory subsystem, exception handling and guest compatibility. Investigate whether selected translated guest operations or basic blocks can execute through MatrixFlow's FP4 circuit representation with a net performance benefit.

The immediate motivation is shortening software-emulated OpenIndiana boot and increasing useful guest compute throughput. These are separate outcomes and must be measured separately.

## Findings from existing MatrixFlow work

The base branch already contains:
- `experiments/emulator_overlay/matrixflow_tcg_fp4_adapter.c`: 64-lane bit-sliced software evaluator for 14 integer-like operations.
- `matrixflow_tcg_fp4_benchmark.c`: scalar-versus-bit-sliced benchmark with packing and unpacking overhead separated.
- `matrixflow_tcg_fp4_tcgblock.c` and `matrixflow_tcg_fp4_tcgblock_fused.c`: persistent TCG-like block experiments.
- x86-64 and ARM64 correctness workflows for the adapter and block tests.
- Existing design and result reports under `experiments/emulator_overlay/`.

These are valuable prerequisites, but **they are not integrated into QEMU**. The current C prototypes independently execute MatrixFlow-style operations and synthetic TCG-like blocks.

### Existing performance evidence (must guide next steps)

1. The 14-operation adapter benchmark passed differential checks but was approximately 38–56x slower end-to-end than scalar C on the measured runner. Packing/unpacking dominates.
2. The mixed TCG-like block matched scalar checksums on x86-64 and ARM64. Results ranged from a small x86-64 win to a substantial ARM64 loss.
3. Fusing bit-plane primitives improved the MatrixFlow implementation but did not provide a consistent win over scalar C. The largest measured x86-64 fused profile was slower than scalar; ARM64 remained materially slower.

Therefore do not connect the current evaluator to QEMU's hot path yet. A QEMU integration that dispatches every guest operation through this representation would likely make boot slower.

## QEMU integration facts

QEMU TCG is the dynamic translator that converts guest instructions into TCG intermediate operations and then emits host execution code. QEMU's TCG plugin API is useful for observing translation blocks, instruction execution and memory activity, but plugins are passive instrumentation: they cannot replace guest state or substitute an execution backend.

Consequently:
- Use a TCG plugin first for profiling and hot-block discovery.
- Treat a plugin as an observability tool, not the acceleration interface.
- A real MatrixFlow execution backend requires deeper QEMU/TCG integration or a supported internal dispatch point; this likely entails a version-pinned QEMU source patch.
- Keep QEMU's normal TCG path as the correctness fallback for unsupported operations.
- Do not confuse QEMU TCI (the interpreter backend) with an extension API. It is a useful reference execution path, not a plug-in backend ABI.

Reference documentation:
- QEMU emulation overview: https://www.qemu.org/docs/master/about/emulation.html
- QEMU TCG plugin API: https://www.qemu.org/docs/master/devel/tcg-plugins.html
- QEMU source: https://github.com/qemu/qemu

## Proposed architecture

```
OpenIndiana x86-64 guest
        |
QEMU x86 frontend / CPU state / memory / devices / exceptions
        |
TCG IR and translated basic blocks
        |
MatrixFlow selection + block compiler (experimental)
        |
FP4 LUT2 graph / packed state / fused SIMD circuit kernels
        |
Host CPU execution (cache-aware); optional GPU target explored separately

Unsupported or unprofitable blocks
        |
QEMU native TCG fallback
```

The adapter should select only operations or blocks that are both semantically supported and predicted to be profitable. It must not convert values to bit-sliced form for every individual instruction. Packing, unpacking, dispatch, state synchronization and fallback costs are part of the performance measurement.

## Staged engineering plan

### Stage 0 — Preserve and reproduce baselines
- Re-run the existing adapter, generic block and fused block workflows from this branch.
- Preserve scalar differential checks and x86-64/ARM64 coverage.
- Record compiler, host CPU, cache topology, ISA, wall time and checksums.
- Do not claim acceleration based on isolated kernel timings.

### Stage 1 — Profile real QEMU guest execution
- Build or obtain a QEMU system emulator with TCG plugin support.
- Boot the same OpenIndiana image and collect translation-block execution counts, hot instruction/basic-block profiles and boot milestones.
- Keep instrumentation overhead measured; run an uninstrumented control boot.
- Separate CPU translation/execution time from firmware, disk I/O, display, network and desktop startup delays.
- Set a short boot qualification window (3–4 minutes) for rapid iteration; timeout with useful diagnostics rather than waiting 15 minutes.

### Stage 2 — Map profitable TCG subsets
- Pin a QEMU source version and enumerate the actual TCG operations generated for the hot guest blocks.
- Start with pure integer operations and explicit width/sign metadata.
- Define precise semantics for flags, overflow, shifts, comparisons and guest-visible side effects.
- Keep loads/stores, atomics, exceptions, privileged operations and helper calls on the QEMU reference path until explicitly implemented.
- Identify long-lived values and block boundaries where MatrixFlow packing can be amortized.

### Stage 3 — Prototype an in-process execution bridge
- Add a version-pinned experimental QEMU patch or internal backend seam; do not misrepresent the passive plugin API as a backend.
- Compile only a tiny, verified subset of TCG blocks to MatrixFlow's existing FP4 graph representation.
- Preserve QEMU's normal TCG path for all other operations.
- Differentially execute the same guest workload through normal TCG and the MatrixFlow path, checking registers, flags, memory and exceptions at defined checkpoints.

### Stage 4 — Optimize only where measured
- Rework the current bit-sliced evaluator to avoid per-operation pack/unpack and generic opcode dispatch.
- Compare scalar C, native QEMU TCG, QEMU TCI, generic MatrixFlow, fused MatrixFlow and SIMD MatrixFlow.
- Test x86-64 AVX2/AVX-512 and ARM64 NEON/SVE where available.
- Record L1/L2/L3-sized working sets and hardware counters when runner permissions allow.
- Consider GPU execution only for sufficiently large batches where transfer and launch costs can be amortized.

### Stage 5 — OpenIndiana boot test
- Run paired uninstrumented QEMU TCG and MatrixFlow-enabled QEMU boots with identical disk/image, memory, vCPU and display settings.
- Measure time to kernel console, service readiness, MATE panel, and browser readiness separately.
- Report median and spread across repeated runs.
- Accept an acceleration claim only if end-to-end wall time improves without correctness regressions.

## Acceptance criteria

A milestone is not a pass merely because code compiles or checksums match.

**Correctness PASS**
- Same guest-visible architectural state at checkpoint boundaries.
- Matching flags, memory effects and exception behaviour for supported operations.
- Unsupported operations correctly fall back to QEMU.

**Performance PASS**
- Net improvement over native QEMU TCG on a representative workload after translation, packing, dispatch and fallback costs.
- No material regression in general guest workloads.
- Repeated measurements on both x86-64 and ARM64 hosts where feasible.

**Boot-time PASS**
- A measurable reduction in OpenIndiana boot-to-MATE or boot-to-browser time, not just a faster arithmetic microbenchmark.

## Scope and claims

MatrixFlow executes as software on host compute resources. Cache-aware data layouts and SIMD may improve locality and useful work per host instruction, but CPU caches do not independently execute instructions and physical CPU clocking is not bypassed. GPU caches are not directly programmable circuit fabric; GPU execution is a separate target with its own memory hierarchy and transfer costs.

The near-term goal is a selective, cache-aware execution path for profitable TCG blocks, not a complete replacement for QEMU and not a claim that all x86 emulation can be accelerated.
