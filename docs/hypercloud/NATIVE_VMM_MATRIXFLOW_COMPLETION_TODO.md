# Native VMM + MatrixFlow Execution — Completion To-Do

Date: 2027-01-02
Working branch: `matrixflow-native-kvm-vmm-v1`
Status: active engineering checklist
Owner: MatrixFlow project

This is the execution checklist for bringing the current Native VMM and MatrixFlow guest-execution exploration to a defensible, usable release candidate. It replaces open-ended research with staged deliverables and explicit stop conditions.

**Scope boundary:** finish a reliable Linux micro-VM control service with a real KVM backend where available, and a clearly labelled software execution path for hosts without KVM. MatrixFlow must only be advertised as a guest execution backend after exact architectural-state equivalence and an end-to-end performance result. Do not promise a general-purpose replacement for QEMU/KVM in this project.

## Release definition

A release candidate is complete when:

- The Native VMM builds and passes its x86-64 and ARM64 software/systemd qualification.
- Real KVM guest execution passes on a host that exposes usable KVM; unsupported hosts report a clear capability result and do not fail mysteriously.
- The control ABI, daemon lifecycle, resource limits, socket permissions and failure handling are tested and documented.
- A documented software fallback runs a bounded, explicitly supported guest workload on both architectures without claiming KVM acceleration.
- The MatrixFlow execution experiment either demonstrates exact guest-state equivalence and a repeatable end-to-end win for a supported block, or is explicitly recorded as not yet production-ready. A negative performance result is a valid research outcome, not a release blocker for the Native VMM.
- CI artifacts and commands are sufficient for another engineer to reproduce each claim.
- No open critical correctness, security or data-loss defects remain.

## Phase 0 — Freeze the baseline and establish evidence

- [x] Keep work isolated on `matrixflow-native-kvm-vmm-v1`; keep `main` untouched.
- [x] Qualify systemd manager activation, service account, socket protection, ABI capability and clean shutdown on x86-64 and ARM64.
- [x] Qualify real KVM guest execution on hosted x86-64 using privileged runner context.
- [x] Confirm hosted ARM64 runner currently lacks `/dev/kvm`; record this as an environment limitation, not a VMM defect.
- [x] Qualify cross-ISA QEMU user-mode TCG guest profiling on x86-64 and ARM64.
- [ ] Keep a single current baseline table of branch SHA, workflow run IDs, host architecture, KVM availability, and pass/fail evidence.
- [ ] Confirm the current QEMU disassembly-profiler workflow passes on both architectures before consuming its output.

## Phase 1 — Finish and harden Native VMM control plane

- [ ] Re-run the complete native VMM test suite after the latest profiler changes; retain strict C11, ASan/UBSan, ABI fuzz and control-server fuzz gates.
- [x] Add explicit fragmented-request and truncated-frame disconnect tests; existing coverage also exercises malformed frame recovery, peer UID rejection, eight concurrent clients and VM/RAM lifecycle. Partial-response disconnect and repeated create/destroy stress remain open.
- [ ] Audit every allocation, mmap, fd and VM/vCPU teardown path for single cleanup ownership and error-path leaks.
- [ ] Review signal handling and the current single-threaded `SIGALRM/setitimer` KVM_RUN timeout assumption. Keep the daemon single-threaded until timeout isolation is redesigned safely.
- [ ] Verify VM/vCPU/memory caps are enforced before allocation and are released after all failure paths.
- [ ] Validate systemd hardening on a real KVM-capable host, including `DevicePolicy`, `DeviceAllow=/dev/kvm`, supplementary `kvm` group, runtime directory and socket permissions.
- [ ] Add an operator smoke-test script: install/check service, query ABI, create/destroy demo VM, inspect logs, stop service, verify socket cleanup.
- [ ] Document the exact supported guest demo, memory map, exit semantics, limits and unsupported features.

**Exit gate:** service and control-plane tests pass on x86-64 and ARM64; real KVM demo passes on at least one trusted KVM host; security and lifecycle checks are green.

## Phase 2 — Complete a useful bounded software fallback

- [ ] Decide and document the fallback contract: QEMU TCG is the reference software engine; MatrixFlow is an optional experimental executor, not a transparent replacement for QEMU.
- [ ] Add an explicit backend capability response: `kvm`, `qemu-tcg`, `matrixflow-experimental`, or `unsupported`, with reason and version.
- [ ] Add a bounded guest workload that can run without `/dev/kvm` on x86-64 and ARM64.
- [ ] Verify guest-visible output, exit status, memory effects and deterministic checksums.
- [ ] Test clean fallback when KVM is absent, inaccessible, or rejects VM creation.
- [ ] Ensure the service never reports a software execution result as a KVM hardware run.
- [ ] Add a documented CLI/API example that selects the backend and shows the resulting capability report.

**Exit gate:** the same supported workload completes correctly on a KVM host and a no-KVM host, with backend identity visible to the caller.

## Phase 3 — Finish real-guest TCG profiling and classify the hot block

- [x] Build pinned QEMU 8.2.2 user-mode TCG with plugin support on x86-64 and ARM64.
- [x] Capture translated block addresses, instruction counts and execution counts.
- [x] Verify deterministic guest workload checksum on both host architectures.
- [ ] Complete instruction disassembly capture and validate every instruction record is present. Capstone-enabled qualification is currently running on x86-64 and ARM64 (run 53261579329).
- [ ] Preserve the two profile JSONL artifacts and publish a compact machine-readable summary.
- [ ] Identify the dominant loop block separately for each guest ISA; do not assume x86 and AArch64 instruction sequences match.
- [ ] Record instruction mnemonic, operands, block inputs/outputs, flags read/written, memory accesses and possible exceptions.
- [ ] Classify operations into: MatrixFlow-supported pure integer operations; operations requiring explicit state handling; and unsupported operations that must fall back to TCG.
- [ ] Keep profile instrumentation out of performance benchmark runs.

**Exit gate:** a reviewed block specification exists for at least one guest ISA, including exact semantics and fallback boundaries.

## Phase 4 — MatrixFlow differential execution prototype

- [ ] Reuse the existing `experiments/emulator_overlay/` FP4 adapter and logic-fabric implementation; do not create a second FP4 evaluator.
- [ ] Pin the source commit and compile flags of every MatrixFlow prototype used in the comparison.
- [ ] Implement a small architectural-state harness for the selected block: input registers, output registers, condition flags and relevant memory.
- [ ] Implement a scalar C reference for exactly the selected guest semantics.
- [ ] Execute the same generated input states through scalar C and MatrixFlow.
- [ ] Differential-test boundary values, carry/borrow cases, signed/unsigned edge cases and randomized inputs.
- [ ] Verify memory side effects and exception/fallback decisions, not just arithmetic outputs.
- [ ] Add a cross-architecture test matrix for x86-64 and ARM64 hosts.
- [ ] Do not execute loads/stores, atomics, privileged instructions, syscalls, exceptions or helper calls in MatrixFlow until each has an explicit tested implementation.
- [ ] Add a dispatcher that returns unsupported blocks to QEMU TCG without losing or partially applying architectural state.

**Exit gate:** exact state equivalence for the supported block subset, with deterministic fallback for every unsupported case.

## Phase 5 — Measure whether MatrixFlow is worth dispatching

- [ ] Benchmark scalar C, QEMU TCG, existing MatrixFlow adapter and the fused/persistent MatrixFlow path.
- [ ] Include packing, unpacking, dispatch, state synchronization, cache misses and fallback overhead.
- [ ] Measure full block wall time and whole-workload wall time; report median and spread across repeated runs.
- [ ] Keep instrumentation disabled during timing.
- [ ] Run on both x86-64 and ARM64; record CPU model, compiler, ISA and cache topology.
- [ ] Test whether keeping state packed across multiple operations removes conversion overhead.
- [ ] Reject any claimed win that only measures the inner LUT kernel.
- [ ] If no end-to-end win appears, record the result and keep MatrixFlow experimental/off by default.

**Exit gate:** either one repeatable, correctness-preserving end-to-end win is demonstrated, or the performance track is explicitly parked with measured evidence. Do not block the Native VMM release on an unprofitable MatrixFlow path.

## Phase 6 — Integration, security review and release candidate

- [ ] Integrate only the backend paths that passed their own exit gates.
- [ ] Keep KVM, QEMU TCG and MatrixFlow experimental backend selection explicit and independently observable.
- [ ] Run the full CI matrix from a clean checkout on x86-64 and ARM64.
- [ ] Run sanitizer, fuzz, lifecycle, protocol, service activation, no-KVM fallback and real-KVM smoke tests.
- [ ] Review privilege boundaries, socket authentication, resource exhaustion, denial-of-service limits and log handling.
- [ ] Add install/uninstall and rollback instructions.
- [ ] Add a release validation report with known limitations and exact supported host/guest combinations.
- [ ] Tag or publish a release candidate only after all release gates are satisfied.
- [ ] Do not merge to `main`, create a PR, or change default-branch state without explicit user approval.

## Current immediate queue

1. [x] Confirmed the original block profiler passes on both host architectures; extended disassembly build exposed an empty-disassembly issue on ARM64.
2. [x] Inspected the failed ARM64 artifact: guest execution and block metadata are valid, but QEMU returned empty disassembly strings because the build did not enable Capstone.
3. [x] Updated the QEMU build to install `libcapstone-dev` and configure with `--enable-capstone`; qualify the new run on both architectures.
4. [ ] After run 53261579329 completes, generate a hot-block instruction summary for x86-64 guest and AArch64 guest independently.
5. [ ] Select the smallest pure-integer block and build the scalar-vs-MatrixFlow differential harness.
6. [x] Added fragmented-request and truncated-frame disconnect/recovery coverage to `test_native_vmm_control.py`; the native VMM workflow is triggered by this change. Continue with partial-response disconnect and repeated lifecycle stress.
7. [ ] Implement and qualify the explicit no-KVM QEMU TCG fallback contract.
8. [ ] Run the complete release gates and publish a factual readiness report.

## Claim discipline

- A passing mock test is not a real KVM guest execution.
- A passing hosted x86-64 KVM run does not prove hosted ARM64 KVM availability.
- Cross-ISA QEMU user-mode execution is not a full-system VM boot.
- A MatrixFlow FP4 logic-fabric test is not guest ISA emulation.
- Correctness is not performance; an inner-kernel speedup is not an end-to-end speedup.
- A software fallback is not hardware KVM.
- A release is complete only for the explicitly documented supported profile.
