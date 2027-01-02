# MatrixFlow Execution Fabric and Native VMM Exploration

Date: 2027-01-02
Branch: `matrixflow-native-kvm-vmm-v1`
Status: first narrow MatrixFlow FP4-to-QEMU AArch64 mid-TB dispatch now works; general execution and performance qualification remain open.

## Objective

Explore whether MatrixFlow's FP4 logic fabric, bit-sliced execution, cache-resident layouts and multidimensional state representations can become a useful guest-execution engine inside the MatrixFlow virtualization stack.

The objective is not to replace working components for ideological reasons. Preserve the native Linux KVM path where the host exposes usable KVM, preserve QEMU's mature guest architecture/device/memory models, and introduce MatrixFlow only at execution points where it is correct and demonstrably useful.

## New hosted-runner evidence

Workflow: `.github/workflows/matrixflow-hosted-kvm-capability.yml`
Commit: `16927e1095e09c556c3d263dc2485758f7d42a43`
Run: https://github.com/pirateal/MatrixFlow/actions/runs/53260106922

- Ubuntu x86-64 hosted runner: `/dev/kvm` exists and reports KVM API version 12 when probed with elevated permissions. The unprivileged Actions account cannot open it, but the workflow's non-interactive sudo probe succeeds. The native VMM then executed its real guest: `MATRIXFLOW_NATIVE_KVM_GUEST_PASS pio=42 hlt=observed`. This is a real KVM guest execution pass on the hosted x86-64 runner, not a mock.
- Ubuntu ARM64 hosted runner: `/dev/kvm` is absent, including under sudo. No native KVM guest execution was possible there.

This means hosted x86-64 CI can qualify the real native KVM path using the privileged runner context. ARM64 still needs a trusted host that exposes KVM, or a software execution route.

## Reuse MatrixFlow research already in the repository

The branch `matrixflow-qemu-tcg-backend-exploration-v1` contains a prior exploration under `experiments/emulator_overlay/`, including the 64-lane bit-sliced adapter for 14 integer-like operations, generic/fused TCG-like block prototypes, persistent tile and multi-accumulator experiments, and x86-64/ARM64 differential workflows.

The prior exploration is explicit that these prototypes are not integrated into QEMU. Earlier measurements found significant end-to-end overhead in packing/unpacking; the adapter was approximately 38–56x slower than scalar C in its measured setup. These historical figures must be reproduced under a common benchmark before drawing comparisons. They are a reason to improve the execution boundary and amortize representation conversion, not a reason to discard the work.

Existing FP4 LUT2 truth-table validation, composed logic fabric, cache-compute experiments and multidimensional lattice tests are reusable building blocks. They are not yet proof of general guest instruction execution or a faster virtual machine.

## Proposed execution architecture

Keep three execution paths distinct and measurable:

1. **Native KVM backend** — use Linux KVM ioctls when the host exposes a usable `/dev/kvm`.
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

**Qualified:** [workflow run 53260824969](https://github.com/pirateal/MatrixFlow/actions/runs/53260824969) completed on both Ubuntu x86-64 and ARM64.

- x86-64 host → AArch64 guest: 1,282 translated blocks; 4,053,743 executions; 88,205,676 estimated guest instructions.
- ARM64 host → x86-64 guest: 1,061 translated blocks; 4,047,316 executions; 68,154,948 estimated guest instructions.
- Both guest workloads completed four million loop iterations and produced checksum `12129079218313585676`.
- The hottest TB executed 3,999,999 times on each host; the top ten TBs accounted for about 99.3% of TB executions.

This is cross-ISA QEMU user-mode TCG, not a full guest OS boot. The counts are dynamic guest instruction estimates, not host instructions, cycles or performance measurements. The two different guest ISAs should not be directly compared as equivalent implementations.

**Exit condition achieved:** both hosts generated nonempty, validated plugin profiles and the workload completed with the expected checksum.

### Experiment 3 — Classify and differentially execute a narrow block

- Extend profiling with per-instruction disassembly or instruction bytes and a pinned decoder.
- Identify the hottest loop's exact guest instructions, register inputs/outputs, flags and memory side effects.
- Start with pure integer blocks whose semantics are already represented by the existing MatrixFlow adapter.
- Keep loads/stores, atomics, privileged operations, exceptions and helper calls on the QEMU reference path until specifically implemented.
- Execute the same block from identical architectural state through QEMU TCG and MatrixFlow.
- Compare guest registers, condition flags, memory effects and exception state at each checkpoint.
- Keep normal TCG as automatic fallback.

**Exit condition:** exact state equivalence across generated and real guest block inputs, including boundary cases.

### Experiment 4 — Remove representation overhead

Investigate block-level and tile-level persistence so values remain in MatrixFlow's packed representation across multiple operations. Compare scalar host C, normal QEMU TCG, current MatrixFlow adapter, fused/persistent MatrixFlow block, and cache-aware/multidimensional layouts.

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

## Current implementation checkpoint

The QEMU 8.2.2 TCG plugin profiler, including Capstone instruction disassembly, is qualified on both Ubuntu host architectures (run `53261579329`). The profile artifacts identify the dominant loop blocks for AArch64 and x86-64 guests; each is a mixed arithmetic/memory/branch block, so neither is dispatched wholesale.

A narrow 64-lane MatrixFlow differential harness reuses the existing FP4 adapter and validates the hot loop's pure arithmetic subgraph against scalar 64-bit semantics on x86-64 and ARM64 (run `53262136655`). The initial x86-64 run exposed an undefined high-bit shift in the adapter's `MOVI`; this was corrected and requalified.

The Native VMM full software suite, including ASan/UBSan and ABI/protocol/control fuzzing, passed on both architectures (run `53262252958`). A bounded QEMU TCG Linux-user runner has also been added to provide an explicitly identified no-KVM guest-process fallback; it is not a full-system VM backend. Both live cross-architecture directions passed in run `53262367644`, with the same deterministic checksum and explicit `kvm_used=false` report.

## Latest implementation milestone — QEMU mid-TB dispatch

The QEMU 8.2.2 AArch64 translator now has a narrow byte-verified MatrixFlow dispatch hook. Run `53269218436` passed on x86-64 host / AArch64 guest: the translator verified eight instruction words captured from the live plugin profile, called the MatrixFlow FP4 helper at guest PC `0x4008b4`, and resumed QEMU TCG at `0x4008d4`. The patched guest produced the same deterministic hash `749148c5fb084bec` as the unpatched TCG baseline. See `MATRIXFLOW_QEMU_MIDTB_DISPATCH.md`.

This is a correctness integration, not a performance result: the helper currently replicates one guest state across 64 FP4 lanes, and only the selected register-only prefix is accelerated. All other code continues through QEMU TCG. The same-PC altered-instruction-byte fallback qualification is pending run `53269892197`.

Remaining before a release candidate: prove byte-mismatch fallback at the same PC; expand architectural-state semantics for flags, memory, exceptions and register aliases; replace the single fixed dispatch site with a safe generated dispatch table and invalidation rules; benchmark complete end-to-end cost; and separately complete full-system KVM/TCG lifecycle and security qualification where required. Reuse `experiments/emulator_overlay/`; do not create a duplicate FP4 evaluator or a second full emulator.


The new fail-closed eligibility classifier and its policy tests are documented in `MATRIXFLOW_TB_ELIGIBILITY.md`. It is deliberately not a dispatcher: the real hottest blocks are rejected because they contain memory/control-flow/flag effects outside the current verified subset.
