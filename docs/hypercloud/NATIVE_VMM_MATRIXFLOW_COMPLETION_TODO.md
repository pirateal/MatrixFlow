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
- [x] Confirm the Capstone-enabled QEMU disassembly-profiler workflow passes on both architectures and inspect both uploaded profile artifacts (run 53261579329).

## Phase 1 — Finish and harden Native VMM control plane

- [x] Re-run the complete native VMM software test suite after the profiler changes; strict C11, ASan/UBSan, ABI fuzz and control-server fuzz passed on x86-64 and ARM64 (run 53262252958).
- [x] Add explicit fragmented-request and truncated-frame disconnect tests; existing coverage also exercises malformed frame recovery, peer UID rejection, eight concurrent clients and VM/RAM lifecycle. Partial-response disconnect and repeated create/destroy stress remain open.
- [ ] Audit every allocation, mmap, fd and VM/vCPU teardown path for single cleanup ownership and error-path leaks.
- [ ] Review signal handling and the current single-threaded `SIGALRM/setitimer` KVM_RUN timeout assumption. Keep the daemon single-threaded until timeout isolation is redesigned safely.
- [ ] Verify VM/vCPU/memory caps are enforced before allocation and are released after all failure paths.
- [ ] Validate systemd hardening on a real KVM-capable host, including `DevicePolicy`, `DeviceAllow=/dev/kvm`, supplementary `kvm` group, runtime directory and socket permissions.
- [ ] Add an operator smoke-test script: install/check service, query ABI, create/destroy demo VM, inspect logs, stop service, verify socket cleanup.
- [ ] Document the exact supported guest demo, memory map, exit semantics, limits and unsupported features.

**Exit gate:** service and control-plane tests pass on x86-64 and ARM64; real KVM demo passes on at least one trusted KVM host; security and lifecycle checks are green.

## Phase 2 — Complete a useful bounded software fallback

- [x] Decide and document the fallback contract: QEMU TCG is the reference software engine; MatrixFlow is an optional experimental executor, not a transparent replacement for QEMU.
- [ ] Add an explicit backend capability response: `kvm`, `qemu-tcg`, `matrixflow-experimental`, or `unsupported`, with reason and version.
- [x] Add a bounded Linux-user guest workload runner using QEMU TCG that does not require `/dev/kvm`; real cross-ISA guest workload already runs on both architectures. Full-system guest fallback remains out of scope for this user-mode runner.
- [x] Verify fallback runner guest-visible output, exit status and deterministic checksum on both hosts; both cross-ISA directions passed in run 53262367644.
- [ ] Test clean fallback when KVM is absent, inaccessible, or rejects VM creation.
- [x] QEMU fallback wrapper explicitly reports `backend=qemu-tcg-user`, `scope=linux-user-process`, and `kvm_used=false`.
- [ ] Add a documented CLI/API example that selects the backend and shows the resulting capability report.

**Exit gate:** the same supported workload completes correctly on a KVM host and a no-KVM host, with backend identity visible to the caller.

## Phase 3 — Finish real-guest TCG profiling and classify the hot block

- [x] Build pinned QEMU 8.2.2 user-mode TCG with plugin support on x86-64 and ARM64.
- [x] Capture translated block addresses, instruction counts and execution counts.
- [x] Verify deterministic guest workload checksum on both host architectures.
- [x] Complete instruction disassembly capture and validate every instruction record is present. Capstone-enabled qualification passed on x86-64 and ARM64 (run 53261579329).
- [x] Preserve the two profile JSONL artifacts and publish the measured block summary in `MATRIXFLOW_GUEST_BLOCK_DIFFERENTIAL.md`.
- [x] Identify the dominant loop block separately for each guest ISA; do not assume x86 and AArch64 instruction sequences match.
- [ ] Record instruction mnemonic, operands, block inputs/outputs, flags read/written, memory accesses and possible exceptions.
- [x] Add a fail-closed instruction eligibility policy; the real hot blocks are still rejected because their memory/control-flow/state effects exceed the verified subset.
- [ ] Keep profile instrumentation out of performance benchmark runs.

**Exit gate:** a reviewed block specification exists for at least one guest ISA, including exact semantics and fallback boundaries.

## Phase 4 — MatrixFlow differential execution prototype

- [x] Reuse the existing `experiments/emulator_overlay/matrixflow_tcg_fp4_adapter.c` for the 64-lane guest-state batch path; no duplicate FP4 evaluator.
- [ ] Pin the source commit and compile flags of every MatrixFlow prototype used in the comparison.
- [x] Implement a bounded typed guest-state reference harness with registers, PC, preserved opaque flags and explicit ISA/width; memory and computed condition flags remain unsupported.
- [x] Implement a scalar C reference for the selected arithmetic subgraph of the profiled loop (full block semantics remain unimplemented).
- [x] Execute identical generated input states through scalar C and the existing MatrixFlow FP4 bit-sliced adapter in a 64-lane differential harness.
- [x] Add 32/64-bit width, immediate operand, add/subtract, bitwise and signed arithmetic-shift cases to the 64-lane differential stream; unsupported-op batch rollback is tested (run `53264371107`).
- [ ] Verify memory side effects and exception/fallback decisions, not just arithmetic outputs.
- [x] Qualify the guest-state scalar and FP4 64-lane differential harness on x86-64 and ARM64 (run `53264371107`).
- [ ] Do not execute loads/stores, atomics, privileged instructions, syscalls, exceptions or helper calls in MatrixFlow until each has an explicit tested implementation.
- [ ] Connect a QEMU-side decoder/dispatcher that returns unsupported blocks to TCG without losing or partially applying architectural state; the current C batch API is not wired into QEMU.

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
4. [x] Run 53261579329 passed; artifacts inspected and hot blocks documented separately for x86-64 and AArch64 guests.
5. [x] Selected a pure-integer arithmetic subgraph from the hottest guest block and added a scalar-vs-MatrixFlow 64-lane differential harness; CI compile-path fix is being qualified.
6. [x] Added fragmented-request and truncated-frame disconnect/recovery coverage to `test_native_vmm_control.py`. [ ] Add partial-response disconnect and repeated lifecycle stress.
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
\n\n## Latest engineering update (2027-01-02)\n\n- Capstone-enabled QEMU profiling passed on both architectures (run `53261579329`); artifacts contain non-empty instruction disassembly. The dominant loop blocks contain memory operations and branches, so only their pure integer arithmetic subgraph is selected initially.\n- Added `experiments/hypercloud/tcg_profile/matrixflow_guest_block_differential.c`, which includes and reuses the existing FP4 adapter, keeps 64 values bit-sliced through the selected arithmetic sequence, and compares outputs against scalar 64-bit reference semantics.\n- Added `.github/workflows/matrixflow-vmm-completion.yml` to compile/run the differential harness and run Native VMM software qualification on x86-64 and ARM64. Initial run `53261950196` exposed a wrong relative include path; corrected in commit `09c91c4003c3e17cb8988feb7021a7289447b4ff`. The corrected run must pass before marking this prototype qualified.\n- This is arithmetic-subgraph differential execution only. It does not yet emulate the full translated block, including memory, flags, branches, exceptions or PC effects.\n
- The first x86-64 differential run exposed an existing undefined shift in `MF_MOVI` above bit 31. Fixed by zero-extending the 32-bit immediate explicitly in commit `f65e76a8f2c1bdcb932a2ff73db07c120f29a01c`; the corrected x86-64/ARM64 qualification is run `53262136655`.

- [x] Selected arithmetic subgraph differential test passed on x86-64 and ARM64; 14-operation FP4 adapter preflight covered 57,344 lane cases, and the selected subgraph passed at 2,000 and 10,000 iterations (run `53262136655`).
- [ ] Completion workflow now runs `make test` to add ABI/protocol/control fuzzing to the existing sanitizer and lifecycle gates; verify the new run before marking the full suite complete.

- [x] Full Native VMM `make test` passed on x86-64 and ARM64 in run `53262252958`, including 50,000 protocol fuzz mutations, 100,000 control-server fuzz mutations, ASan/UBSan, ABI tests, control lifecycle tests, service-profile tests and end-to-end control tests. Hosted runners lacked usable KVM in this run, so guest KVM execution was explicitly skipped.
- [x] Added an explicit QEMU TCG Linux-user fallback runner (`matrixflow_guest_runner.py`) and tests. It labels itself `qemu-tcg-user`, declares `kvm_used=false`, preserves the guest exit status and imposes a bounded timeout. The live QEMU fallback qualification is running in the latest profiling workflow.

- [x] QEMU TCG Linux-user fallback live execution passed in both directions in run `53262367644`: x86-64 host/AArch64 guest and ARM64 host/x86-64 guest. Both returned checksum `12129079218313585676`, exit code 0, `backend=qemu-tcg-user`, `kvm_used=false`.

 
## Conservative translated-block eligibility gate

- [x] Added `matrixflow_tb_eligibility.py`: a fail-closed policy prototype that rejects memory, branches, flag-setting or unknown operations and never dispatches code.
- [x] Added synthetic positive/negative policy tests for x86-64 and AArch64.
- [x] Added profile-workflow validation that the hottest mixed-effect real guest TB remains on QEMU TCG. Synthetic x86-64/ARM64 policy tests passed in run `53263283975`; live profile validation is pending run `53263615515` (an earlier attempt exposed and fixed a shell line-continuation issue).
- [ ] Implement a typed architectural-state ABI and transactional dispatch/rollback; the current eligibility label is not sufficient for execution.

- [x] Added `matrixflow_guest_state_txn.c`: typed minimal guest-state reference and all-or-nothing transaction/rollback tests. Strict C11 x86-64 and ARM64 qualification passed in run `53263650960` (`MATRIXFLOW_GUEST_STATE_TXN_PASS`). This is not yet a QEMU state bridge or MatrixFlow execution backend.


## Latest verified MatrixFlow execution progress (2027-01-02)

- [x] Added conservative real-profile TB eligibility classifier and synthetic positive/negative tests. Real profile workflow run `53263615515` passed both host architectures; all 1,277 x86-64 guest TBs in that profile were correctly rejected to TCG, including the hottest loop block (3,999,999 executions). No unsafe whole-block dispatch is attempted.
- [x] Added a typed guest-state transaction harness with explicit immediate/register operands, width checks, ISA validation, bounded register counts, and atomic rollback.
- [x] Connected that typed stream to the existing FP4 bit-sliced adapter for 64-lane AArch64 execution. Every lane's full state was compared with scalar C, and a rejected batch was verified to leave all lanes unchanged.
- [x] The FP4 guest-state batch and full Native VMM software qualification passed on x86-64 and ARM64 in run `53264371107`.
- [ ] Run the updated real-profile workflow after the latest adapter changes; run `53264370983` is building pinned QEMU on both architectures.
- [ ] Decode actual QEMU/Capstone guest instruction records into typed operations, then prove state equivalence before any QEMU dispatch integration.
- [ ] Integrate the MatrixFlow batch API into QEMU with precise fallback; current typed streams are test-authored and do not originate from QEMU.
