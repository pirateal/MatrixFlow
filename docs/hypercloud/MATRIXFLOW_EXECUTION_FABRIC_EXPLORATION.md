# MatrixFlow Execution Fabric and Native VMM Exploration

Date: 2027-01-02
Branch: `matrixflow-native-kvm-vmm-v1`
Status: research and implementation plan; no MatrixFlow/QEMU integration claimed yet

## Objective

Explore whether MatrixFlow's FP4 logic fabric, bit-sliced execution, cache-resident layouts and multidimensional state representations can become a useful guest-execution engine inside the MatrixFlow virtualization stack.

The objective is not to replace working components for ideological reasons. Preserve the native Linux KVM path where the host exposes usable KVM, preserve QEMU's mature guest architecture/device/memory models, and introduce MatrixFlow only at execution points where it is correct and demonstrably useful.

## New hosted-runner evidence

Workflow: `.github/workflows/matrixflow-hosted-kvm-capability.yml`
Commit: `16927e1095e09c556c3d263dc2485758f7d42a43`
Run: https://github.com/pirateal/MatrixFlow/actions/runs/53260106922

- Ubuntu x86-64 hosted runner: `/dev/kvm` exists and reports KVM API version 12 when probed with elevated permissions. The unprivileged Actions account cannot open it, but the workflow's non-interactive sudo probe succeeds. The native VMM then executed its real guest: `MATRIXFLOW_NATIVE_KVM_GUEST_PASS pio=42 hlt=observed`. This is a real KVM guest execution pass on the hosted x86-64 runner, not a mock.
- Ubuntu ARM64 hosted runner: `/dev/kvm` is absent, including under sudo. No native KVM guest execution was possible there.
- The workflow conclusion is success for both jobs because absence of KVM on a runner is recorded as unavailable, not as a test failure. Read the explicit probe/guest markers when interpreting the result.

This changes the practical strategy: x86-64 hosted CI can now qualify the real native KVM path using the privileged runner context. ARM64 still needs a trusted host that exposes KVM, or a software execution route.

## Reuse MatrixFlow research already in the repository

The branch `matrixflow-qemu-tcg-backend-exploration-v1` contains a substantial prior exploration under `experiments/emulator_overlay/`, including:

- `matrixflow_tcg_fp4_adapter.c`: 64-lane bit-sliced software evaluator for 14 integer-like operations.
- Generic and fused TCG-like block prototypes, persistent tile and multi-accumulator experiments.
- Differential correctness and x86-64/ARM64 workflows.
- Reports covering the adapter, fused blocks, cache-resident tiles, SIMD tiles and code-generation audits.

The prior exploration is explicit that these prototypes are not integrated into QEMU. It also records important performance evidence: the initial 14-operation adapter was approximately 38–56x slower end-to-end than scalar C in its measured setup, largely due to packing/unpacking; later fused/block variants did not show a consistent win. These are reasons to improve the execution boundary and amortize representation conversion, not reasons to discard the work.

Existing FP4 LUT2 truth-table validation, composed logic fabric, cache-compute experiments and multidimensional lattice tests are reusable building blocks. They are not yet proof of general guest instruction execution or a faster virtual machine.

## Proposed execution architecture

Keep three execution paths distinct and measurable:

1. **Native KVM backend** — use Linux KVM ioctls when the host exposes a usable `/dev/kvm`. This remains the preferred native virtualization path where available.
2. **QEMU TCG reference backend** — use QEMU for guest CPU semantics, memory management, devices, exceptions and compatibility. It remains the correctness reference and fallback.
3. **MatrixFlow execution backend (experimental)** — selectively execute verified, profitable translated guest blocks or subgraphs using MatrixFlow's FP4 representation and host-CPU kernels. Unsupported or unprofitable work returns to normal QEMU TCG.

Conceptual flow:

```
Guest image / workload
        |
QEMU machine model: CPU state, MMU, memory, devices, exceptions
        |
TCG translation and block profiling
        |
MatrixFlow block eligibility + cost model
        |                         |
verified profitable block        unsupported / unprofitable block
        |                         |
FP4 LUT graph / packed lanes      normal QEMU TCG
        |
CPU cache-aware / multidimensional kernels
        |
architectural state checkpoint and differential validation
```

Do not begin by writing a second general-purpose x86 or ARM emulator. QEMU already owns the difficult guest-compatibility responsibilities. A MatrixFlow software VMM may later be useful for a constrained guest ISA or microVM profile, but it should be a separate track from selective execution inside QEMU.

## Ordered experiments

### Experiment 1 — Reproduce and normalize the existing evidence

- Pin the exact QEMU-TCG exploration branch commit and record source revisions for each prototype.
- Re-run the existing adapter, TCG-like block, fused block, persistent-tile and SIMD workflows on x86-64 and ARM64.
- Preserve exact differential checks against scalar reference execution.
- Record total block cost, including packing, unpacking, dispatch, state synchronization and fallback—not only the inner FP4 kernel.
- Record host CPU, ISA, cache topology, compiler and runner environment.

**Exit condition:** reproducible baseline table with correctness and end-to-end costs.

### Experiment 2 — Build a real guest execution profile

- Use QEMU TCG plugin instrumentation to collect translation-block execution counts and hot-block metadata from a fixed guest workload.
- Run a separate uninstrumented control to quantify profiling overhead.
- Separate guest CPU execution from firmware, disk, display and device I/O.
- Do not treat the passive TCG plugin API as a replacement backend; it is for observation and profiling only.

**Exit condition:** a small set of frequently executed, predominantly integer TCG blocks with known input/output state and side effects.

### Experiment 3 — Differential MatrixFlow block execution

- Pin one QEMU version and identify a narrow internal TCG integration seam; expect a version-specific QEMU patch if needed.
- Start with pure integer blocks whose semantics are already represented by the existing adapter.
- Keep loads/stores, atomics, privileged operations, exceptions and helper calls on the QEMU reference path until specifically implemented.
- Execute the same block from identical architectural state through QEMU TCG and MatrixFlow.
- Compare guest registers, condition flags, memory effects and exception state at each checkpoint.
- Keep normal TCG as automatic fallback.

**Exit condition:** exact state equivalence across generated and real guest block inputs, including boundary cases.

### Experiment 4 — Remove representation overhead

Investigate block-level and tile-level persistence so values remain in MatrixFlow's packed representation across multiple operations. Compare:
- scalar host C;
- normal QEMU TCG;
- current MatrixFlow bit-sliced adapter;
- fused/persistent MatrixFlow block;
- cache-aware and multidimensional layouts.

Measure full block wall time and throughput. A faster LUT primitive is not a performance pass if conversion overhead makes the block slower.

**Exit condition:** repeatable end-to-end win on at least one real guest workload without regressions in correctness. If there is no win, retain the correctness result and stop optimizing that path.

### Experiment 5 — Cross-architecture and backend policy

- Test x86-64 and ARM64 host execution independently.
- Use native KVM where available; use QEMU TCG plus MatrixFlow experiments where KVM is absent.
- Do not imply that remote GitHub runners combine into one shared physical CPU or provide shared low-latency guest RAM.
- Evaluate distributed execution only for independent guest contexts or coarse-grained tasks after local execution is stable.

## Acceptance criteria

**Correctness:** identical guest-visible architectural state for the supported block subset; precise fallback for unsupported blocks; no lost memory or exception effects.

**Performance:** repeatable end-to-end improvement over QEMU TCG for a representative guest workload after all conversion, dispatch and synchronization costs. Report neutral and negative results.

**Compatibility:** QEMU remains responsible for the guest machine model and provides the fallback. No claim of arbitrary guest compatibility from the MatrixFlow subset.

**Portability:** x86-64 and ARM64 are tested separately; hardware KVM availability is reported independently from MatrixFlow software execution.

## Boundaries and claims

- FP4 here means MatrixFlow's four-bit LUT truth-table encoding, not IEEE FP4 floating-point arithmetic.
- Bit-sliced and multidimensional MatrixFlow execution runs as software on ordinary host CPUs unless a separately qualified hardware target exists.
- Cache-aware layouts can improve locality; caches do not independently execute instructions.
- A MatrixFlow TCG block backend is not itself KVM and does not create a missing host `/dev/kvm`.
- The native KVM VMM and the MatrixFlow/QEMU execution backend are complementary paths, not competing claims.

## Current implementation checkpoint — real-guest TCG profiler added

Added `experiments/hypercloud/tcg_profile/matrixflow_tcg_profile.c` and `guest_workload.c`, plus `.github/workflows/matrixflow-tcg-real-guest-profile.yml`. The workflow cross-compiles a static guest workload for the opposite ISA and runs it through QEMU user-mode TCG on both Ubuntu x86-64 and ARM64. The plugin records translated-block addresses, guest instruction counts and dynamic block execution counts.

This is an instrumentation qualification experiment, not a full guest OS boot and not a MatrixFlow execution backend. The workflow and source are committed, but no hosted run result has yet been observed for this workflow. Do not treat the code as qualified until both jobs run and their artifacts are inspected. The workflow dispatch trigger is present; if the repository integration does not automatically trigger the workflow for API-created commits, it must be dispatched through an authorized Actions workflow-dispatch mechanism or by a normal branch push.

Detailed experiment specification: `docs/hypercloud/MATRIXFLOW_TCG_GUEST_PROFILING.md`.

Next: obtain a clean x86-64 and ARM64 profiler run, inspect hot-block artifacts, then add instruction-byte/disassembly metadata and identify blocks suitable for the existing MatrixFlow FP4 operation subset. Do not change QEMU's execution hot path before we have a reproducible profile and a differential correctness harness. Reuse the existing `experiments/emulator_overlay/` implementations; do not fork a duplicate FP4 evaluator or build a second full emulator.
