# Native KVM VMM end-to-end completion checklist

Branch: `matrixflow-native-kvm-vmm-v1`  
Base: `matrixflow-hypercloud-virtualization-v1`  
Isolation rule: keep `main` unchanged; do not open or merge a PR without approval.

## Current verified baseline

Latest complete two-architecture CI: [run 53256151139](https://github.com/pirateal/MatrixFlow/actions/runs/53256151139) — success on x86-64 and ARM64. It includes stateful resource-lifecycle fuzzing, coverage-guided accept4/SO_PEERCRED client-path fuzzing, live unauthorized-UID rejection/recovery, and eight simultaneous authorized clients. The optional physical-KVM jobs were skipped because no trusted KVM-labelled self-hosted runners are registered.

- [x] Native C11 x86-64 and AArch64 KVM backends compile with strict warnings.
- [x] Fixed guest execution paths exist: x86-64 PIO value 42 then HLT; AArch64 MMIO write value 42.
- [x] Mock KVM tests cover guest exits, malformed exits, memory-slot validation and cleanup.
- [x] Pointer-free versioned control ABI and same-UID Unix socket service.
- [x] QUERY, VM lifecycle, VMM-owned RAM, memory slots and fixed guest execution are implemented.
- [x] Python client exposes RAM, slots, fixed guest execution and managed vCPU lifecycle; opt-in HyperCloud worker guest-execution wrapper exists.
- [x] Latest x86-64 and ARM64 full qualification, including coverage-guided control-dispatch fuzzing, KVM_RUN cancellation, systemd unit parsing and dedicated-account service runtime smoke test: [53254750530](https://github.com/pirateal/MatrixFlow/actions/runs/53254750530).
- [x] End-to-end qualification harness added for control-plane query, VM lifecycle, and explicit KVM-unavailable behavior.
- [x] VMM-owned page-aligned anonymous guest RAM allocation with opaque per-process tokens (maximum 256 MiB per VM, 1 GiB process-wide; bounded backing count).
- [x] Memory-slot SET/REMOVE through `KVM_SET_USER_MEMORY_REGION`, with VM-scoped backing ownership, GPA overlap checks, duplicate-slot rejection, and backing lifetime protection.
- [x] Fixed, bounded guest execution command through the control socket: VMM allocates RAM, registers the slot, creates/initializes a vCPU, runs the built-in architecture-specific guest, validates PIO/MMIO result, and tears resources down.
- [x] VM teardown closes the KVM VM fd before releasing all owned host RAM mappings.
- [x] Mock control-plane tests cover RAM, slot ownership, overlap/busy-free rejection, vCPU guest exits and cleanup on x86-64 and ARM64; ASan/UBSan pass.
- [x] Python control/client and worker tests pass on both architectures; the suite now includes managed vCPU wire encoding and multi-vCPU cleanup. See the latest successful runs in the branch Actions history.
- [x] Control socket uses same-UID peer checks, bounded I/O waits, and inode-checked cleanup.
- [ ] Physical KVM guest execution on x86-64 and ARM64: hosted GitHub runners do not expose usable `/dev/kvm`, so this remains unqualified.
- [x] Added opt-in self-hosted KVM hardware workflow jobs for x86-64 and ARM64; actual qualification awaits registered trusted hosts.

## Ordered engineering work

1. [x] **Guest RAM ownership**
   - Add VMM-owned, page-aligned anonymous RAM allocations and opaque allocation tokens.
   - Explicit allocate/free semantics; opaque VMM-generated tokens only, never process pointers over the ABI.
   - Track allocation size, ownership, and references per VM.
2. [x] **Memory-slot lifecycle**
   - Implement SET/REMOVE over `KVM_SET_USER_MEMORY_REGION`.
   - Validate slot bounds, page alignment, GPA overflow, overlap, backing ownership, and duplicate slot use.
   - Keep backing memory alive until slot removal / VM destruction; reject free while a slot references it.
3. [x] **Managed multi-vCPU lifecycle for the fixed guest**
   - Added VM-scoped `VCPU_CREATE`, `VCPU_RUN`, and `VCPU_STOP` operations for up to 16 vCPUs per VM.
   - Bound eight-exit execution; validate KVM run mapping and PIO/MMIO payloads; reject duplicate IDs and reruns; VM destruction cleans active vCPUs.
   - Limitation: the API installs the fixed built-in guest; arbitrary guest code and caller-configurable register state remain unsupported.
4. [x] **Control-plane guest execution**
   - Added `VM_RUN_DEMO` using VMM-owned memory and a VMM-created vCPU.
   - Returns structured result value and exit count; accepts no arbitrary guest code or host paths.
5. [ ] **End-to-end hardware qualification**
   - Run query → VM create → RAM allocate → slot register → vCPU create/run → expected PIO/MMIO exit → teardown on real KVM-enabled x86-64 and ARM64 hosts.
   - Keep mock tests as unit tests, not a substitute for hardware qualification.
6. [x] **Opt-in worker integration**
   - Added `VmWorkerExecutor.native_vmm_run_demo_guest()` to create, run, and destroy the fixed native guest VM with failure cleanup; dedicated worker tests are in CI.
   - QEMU remains the default VM launch/stop backend until real KVM guest execution is qualified. Do not silently switch existing worker operations.
7. [ ] **Remaining security and operations**
   - [x] Bounded VM/backing counts, 256 MiB per-VM and 1 GiB process-wide guest RAM quotas.
   - [x] Same-UID socket access, five-second client I/O deadlines, inode-checked socket cleanup, and kernel fd/mapping cleanup on process exit.
   - [x] Structured audit events for command success/failure, malformed sizes/truncated frames, peer rejection and accept errors (no guest payloads or backing tokens logged).
   - [x] Adversarial protocol tests for oversized declared lengths, invalid magic, unknown commands and post-rejection daemon recovery.
   - [x] Add coverage-guided fuzzing of the control protocol request framing and command-dispatch path.
   - [x] Added a Clang libFuzzer target that drives the actual `serve_client` socket parser/dispatcher through a socketpair, with KVM syscalls stubbed unavailable, ASan/UBSan and 100,000 runs per architecture.
   - [x] Added a separate ABI header/memory-slot field validator fuzzer with ASan/UBSan and 50,000 runs per architecture.
   - [x] Extract the accept4/client credential/dispatch path into a directly testable function and fuzz it through real abstract-namespace Unix sockets, including SO_PEERCRED for the current UID; the daemon remains intentionally single-threaded.
   - [x] Add an eight-client simultaneous QUERY stress test against the live dedicated-account daemon; all clients receive valid responses after an unauthorized peer is rejected.
   - [x] Add stateful control-dispatch fuzz sequence for VM create → RAM allocate → memory-slot set → busy-free rejection → slot remove → RAM free → VM destroy, with fake KVM fd/ioctl responses and real VMM allocator/ownership logic under ASan/UBSan.
   - [x] Added a two-second wall-clock bound to every KVM_RUN ioctl. SIGALRM interrupts a stalled KVM_RUN and returns -ETIMEDOUT; the mock suite verifies a deliberately non-returning KVM_RUN is interrupted. The daemon is single-threaded and the timeout uses process-wide ITIMER_REAL.
   - [x] Added a deterministic one-million-iteration ABI header/memory-slot validator mutation regression, built and run with AddressSanitizer and UndefinedBehaviorSanitizer (`make abi-fuzz-test`). This checks that every accepted mutated structure still satisfies the validator invariants; it is a regression harness, not coverage-guided fuzzing and not a substitute for socket-state-machine fuzzing.
   - [x] Added optional systemd service profile using dedicated `matrixflow-vmm` account, `kvm` supplementary group, `/dev/kvm`-only device access, AF_UNIX-only sockets, systemd seccomp syscall filtering, and filesystem/process hardening; four static profile tests are part of `make test`.
   - [x] Added CI installation of the unit and `systemd-analyze verify` syntax validation on both architecture runners.
   - [x] Added an unprivileged dedicated-account runtime smoke test on both architectures: launch the control daemon as `matrixflow-vmm`, verify mode-0600 socket ownership, issue QUERY from the same UID, temporarily relax socket mode to prove a different UID is rejected by SO_PEERCRED, verify the daemon serves the legitimate UID again, and verify graceful SIGTERM socket cleanup.
   - [x] Install and activate the actual systemd unit under a running system manager in hosted CI on both x86-64 and ARM64; verify active state, protected mode-0600 socket, same-UID QUERY/ABI capability response, and clean stop/socket removal. [Run 53259617511](https://github.com/pirateal/MatrixFlow/actions/runs/53259617511).
   - [ ] Validate `/dev/kvm` device access and the complete service policy on trusted physical KVM hosts; hosted runners do not expose usable KVM. Do not accept arbitrary guest content until deployment and security review are complete.
   - Document that this prototype is not a production hypervisor and does not support untrusted guest images.

## Exit criteria for “end-to-end working”

A complete pass requires a real KVM host to execute the guest through the control service, observe the expected architecture-specific I/O exit, and release every vCPU, memory mapping, slot, VM fd, and KVM fd. A green hosted CI run without `/dev/kvm` proves compilation, deterministic tests, protocol behavior, and graceful capability detection only.


## Guest RAM and memory-slot control implementation — 2027-01-02

The control ABI now includes VM-scoped RAM allocation and free commands, plus a VM-scoped memory-slot message carrying an opaque backing token. The service allocates page-aligned anonymous host RAM itself; client-provided host pointers are never accepted. Each VM is limited to 32 backing allocations and 256 MiB total guest RAM. Tokens are generated by the VMM and are scoped to the owning VM.

Memory-slot registration verifies the ABI message, VM and token ownership, allocation bounds, slot range, page alignment, GPA overflow, duplicate slot use, overlapping guest ranges, and reuse of one backing token across slots before issuing `KVM_SET_USER_MEMORY_REGION`. Removing a slot issues the KVM zero-size region operation. Freeing a backing still referenced by a slot is rejected with `-EBUSY`. VM destruction closes the VM fd before unmapping all backing allocations, so the kernel cannot retain references to released userspace RAM.

The Python client exposes `allocate_ram`, `free_ram`, `set_memory_slot`, and `remove_memory_slot`. Capability-gated control tests now exercise allocation, registration, duplicate rejection, busy-free rejection, removal, release, and repeated-free rejection when a real KVM device is available. The hosted GitHub runners do not expose usable `/dev/kvm`, so this real ioctl path remains pending hardware qualification; CI can still validate the compile, ABI, mock guest and unavailable-device path.


## Control-managed fixed guest execution — 2027-01-02

Added `VM_RUN_DEMO` to the local ABI. The C service now creates a VMM-owned page of guest RAM, registers it as guest physical memory, creates and initializes one architecture-specific vCPU, maps and bounds-checks `kvm_run`, runs a fixed built-in guest, validates the expected result, removes the memory slot, frees RAM, and closes the vCPU. x86-64 validates the PIO write of 42 followed by HLT; AArch64 validates the 64-bit MMIO write of 42. The Python client exposes `run_demo_guest(vm_id)`; the capability-gated end-to-end test now invokes this command on the VM managed by the control service rather than running an unrelated standalone VM.

This closes the code path from Python client → Unix control socket → managed KVM VM → VMM-owned RAM → vCPU → validated guest exit on hosts with KVM. The hosted runners still lack usable `/dev/kvm`, so CI can only verify the unavailable-device branch and all compile/mock/ABI tests. Real end-to-end hardware execution remains an explicit outstanding qualification item.


The control ABI version is now 2. This intentionally marks the VM-scoped memory-slot message layout and new RAM/guest-execution commands as incompatible with the earlier version-1 draft; the C server and Python client are updated together.


## HyperCloud worker integration

The worker now exposes `native_vmm_run_demo_guest()`, which creates a native VM through the local control client, executes the fixed demo guest, and destroys the VM on both success and failure. Focused worker tests verify normal teardown, failure teardown, and missing-endpoint rejection. This is an explicit opt-in diagnostic path; QEMU remains the default for normal worker create/stop/restore operations.


## Latest CI result — 2027-01-02

[Run 53250297023](https://github.com/pirateal/MatrixFlow/actions/runs/53249866311) completed successfully on both Ubuntu x86-64 and ARM64. Strict compilation, original KVM mocks, ABI tests, control-plane RAM/slot/vCPU mocks, sanitized control mocks, eleven Python control/client tests, the capability-gated end-to-end test, and three HyperCloud worker tests all passed. The only skipped portion is real KVM hardware execution because neither hosted runner exposes a usable `/dev/kvm`.


The backing allocator now enforces a 1 GiB process-wide guest RAM cap in addition to the 256 MiB per-VM cap. Slot registration rejects both overlapping GPA ranges and mapping the same backing token into multiple slots. Mock control tests verify these conditions and assert the process-wide quota accounting returns to zero after teardown.


## Protocol and hardware workflow hardening — 2027-01-02

- [x] Control service audit events and malformed-frame rejection.
- [x] Protocol regression tests verify oversized frame lengths do not cause unbounded reads/allocations, invalid magic is rejected, unknown commands return `-ENOTSUP`, and a valid QUERY succeeds after the rejected requests.
- [x] E2E test always destroys a created VM in a `finally` block and asserts the architecture-specific guest exit count.
- [x] Optional `workflow_dispatch` hardware jobs added for trusted self-hosted x86-64 and ARM64 KVM hosts; they require an accessible `/dev/kvm` and run both standalone and control-service guest execution.
- [x] VM-scoped multi-vCPU create/run/stop/destroy API for the fixed demo guest (up to 16 vCPUs).
- [ ] Physical hardware runs on both architectures, including the two-vCPU control E2E.
- [x] Optional dedicated unprivileged systemd VMM service and seccomp profile supplied with static tests.
- [x] Hosted x86-64 and ARM64 systemd activation, runtime socket permissions, QUERY, and clean shutdown: [run 53259617511](https://github.com/pirateal/MatrixFlow/actions/runs/53259617511).
- [ ] Validate KVM device access and service operation against `/dev/kvm` on real x86-64 and ARM64 hosts.


## Managed vCPU API — implementation completed, hardware pending

- [x] ABI commands `VCPU_CREATE`, `VCPU_RUN`, and `VCPU_STOP` are wired through the C control service.
- [x] Python client methods `create_vcpu`, `run_vcpu`, and `stop_vcpu`.
- [x] Per-VM limit of 16 vCPUs; duplicate IDs rejected.
- [x] Per-vCPU fd and `kvm_run` mapping ownership; bounded eight-exit execution; architecture-specific PIO/MMIO payload validation.
- [x] Re-run of completed vCPU rejected; VM destruction tears down any active vCPUs and RAM.
- [x] Mock tests run two vCPUs independently and verify active-vCPU teardown; Python wire-encoding tests.
- [x] QUERY advertises `MF_VMM_ABI_CAP_MANAGED_VCPU`.
- [ ] Hardware E2E exercises two managed vCPUs on both real KVM architectures when self-hosted hosts are available.
- [ ] General guest code loading and caller-configurable initial CPU state are deliberately outside this fixed-demo milestone.


The latest code path now includes independently managed vCPUs in addition to the fixed `VM_RUN_DEMO` convenience operation. Hardware E2E tests create two vCPUs in one managed VM, run both, then stop them and release their shared RAM slot; VM-level teardown remains the final cleanup guard. The deterministic control mock also leaves a third vCPU active and verifies that VM destruction reclaims it and its registered RAM.


## Latest successful two-architecture qualification

[Run 53251327944](https://github.com/pirateal/MatrixFlow/actions/runs/53251327944) passed on Ubuntu x86-64 and ARM64 after adding the managed multi-vCPU API, active-vCPU teardown checks, randomized protocol-header robustness test, and audit events. Each architecture passed strict builds, KVM mocks and sanitized mocks, 11 Python control/client tests, the capability-gated end-to-end harness, and three HyperCloud worker tests. Both optional self-hosted hardware jobs were skipped because no matching KVM-labeled self-hosted runners were registered for this run. No physical KVM guest execution is claimed.


The managed-vCPU boundary test now explicitly verifies that ID 16 is rejected (the valid range is 0–15). The latest run [53251704985](https://github.com/pirateal/MatrixFlow/actions/runs/53251704985) passed on both architectures with this test included.


## Unprivileged service and seccomp profile

- [x] Added `matrixflow-native-vmm.service` with dedicated `matrixflow-vmm` account, `kvm` group access, device cgroup allowlist for `/dev/kvm`, AF_UNIX-only networking, `NoNewPrivileges`, and systemd seccomp `SystemCallFilter`.
- [x] Added static tests for account, device, syscall and filesystem restrictions; wired into `make test`.
- [ ] Install/validate against actual systemd on both target architectures. This profile is not activated by CI and does not replace a security review.


## Latest full CI including systemd hardening profile

[Run 53251704985](https://github.com/pirateal/MatrixFlow/actions/runs/53251704985) passed on x86-64 and ARM64. Each architecture passed the native build, KVM mock and ASan/UBSan suites, 11 control/client protocol tests, four systemd/seccomp profile tests, the capability-gated E2E test, and three HyperCloud worker tests. The optional real-hardware jobs were skipped because no KVM-labeled self-hosted runners were registered. No physical KVM execution is claimed.


## ABI mutation-fuzz regression — 2027-01-02

Added `experiments/hypercloud/native_vmm/fuzz_abi.c` and wired it into the normal `make test` path. The deterministic harness performs one million seeded byte-mutation trials against the fixed-width ABI header and memory-slot validators, checks the invariants of every accepted structure, and explicitly exercises null pointers, invalid page sizes and guest-address overflow. It is compiled with AddressSanitizer and UndefinedBehaviorSanitizer. This improves repeatable parser-boundary coverage but is not coverage-guided fuzzing; socket framing/state-machine fuzzing and vCPU wall-clock cancellation remain open.


## Latest qualification after ABI mutation-fuzz addition

[Run 53252361403](https://github.com/pirateal/MatrixFlow/actions/runs/53252361403) passed on Ubuntu x86-64 and ARM64 after the one-million-iteration ABI mutation regression was wired into `make test`. Both architecture jobs passed strict builds, KVM mocks, ASan/UBSan suites, the new ABI fuzz regression, Python control/client tests, service-profile static tests, capability-gated E2E, and HyperCloud worker integration. The hosted runners still did not provide usable `/dev/kvm`; physical guest execution and the opt-in self-hosted KVM jobs remain unqualified/skipped.


## Wall-clock vCPU cancellation and coverage-guided ABI fuzzing — 2027-01-02

The control service now bounds each `KVM_RUN` ioctl to two seconds. A temporary SIGALRM handler interrupts a stalled ioctl and maps the timeout to `-ETIMEDOUT`; the previous signal handler is restored and the timer is disarmed on return. The control mock deliberately blocks inside its mocked KVM_RUN and verifies that the deadline interrupts it. This is a process-wide timer and is intentionally scoped to the current single-threaded daemon architecture; if the service becomes multithreaded, replace this mechanism with per-vCPU cancellation/eventfd or an equivalent thread-safe design.

Added `fuzz_protocol_libfuzzer.c`, a Clang libFuzzer entry point that mutates fixed-width ABI protocol headers and memory-slot fields under ASan/UBSan. The standard qualification runs 50,000 mutations per architecture. The successful two-architecture run [53253650180](https://github.com/pirateal/MatrixFlow/actions/runs/53253650180) reported libFuzzer coverage growth (x86-64: 15 coverage edges / 23 features; ARM64: 15 edges / 24 features), passed the mock timeout test, and completed the full CI jobs. This fuzzes ABI/frame validators, not the entire daemon socket/state machine; that broader fuzzing remains open.

The workflow now also installs the service unit into the ephemeral runner and invokes `systemd-analyze verify` after creating the dedicated account/group and installing the control binary. This checks systemd's unit parser on both architectures; it does not activate the service, exercise /dev/kvm permissions, or replace real-host service deployment and runtime review.


## Control socket dispatcher fuzz qualification — 2027-01-02

Added `fuzz_control_server.c`, a coverage-guided libFuzzer harness that sends arbitrary bounded frames through the real `serve_client` read/validate/dispatch/response path over a Unix socketpair. KVM open/ioctl operations are stubbed unavailable; the harness asserts that every iteration leaves no VM or guest-RAM allocation behind. The workflow performs 100,000 mutations per architecture under ASan/UBSan. [Run 53253887165](https://github.com/pirateal/MatrixFlow/actions/runs/53253887165) passed on x86-64 and ARM64 with 48 coverage edges and 55 features reported by the dispatcher harness on each. Fuzzing of the outer accept loop, peer credentials, concurrent clients and longer stateful sequences remains future hardening.

The same run passed the ABI validator fuzzer, two-second KVM_RUN timeout regression, all existing mocks and sanitizers, Python control/client and worker tests, systemd unit parser verification, and both architecture jobs. Optional physical KVM hardware jobs were skipped because no trusted KVM-labelled self-hosted runners are registered.


## Dedicated-account service runtime qualification — 2027-01-02

The CI workflow now installs the built control binary and service unit, creates the dedicated `matrixflow-vmm` account and `kvm` group, verifies the unit with `systemd-analyze verify`, then launches the daemon as the dedicated account without systemd. It checks the socket is mode 0600, sends a QUERY request from a client running under the same UID, verifies the ABI capability response, sends SIGTERM, and checks the socket is removed. Both x86-64 and ARM64 passed this process-level runtime test in [run 53254750530](https://github.com/pirateal/MatrixFlow/actions/runs/53254750530). This does not exercise systemd's runtime sandbox or `/dev/kvm` device policy; actual unit activation on trusted target hosts remains open.


## Latest complete qualification summary

[Run 53254750530](https://github.com/pirateal/MatrixFlow/actions/runs/53254750530) passed both architecture jobs with the coverage-guided socket-dispatch fuzzer, ABI mutation fuzzer, wall-clock KVM_RUN timeout regression, systemd unit parser validation and dedicated-account control-service runtime smoke test. Physical KVM hardware jobs remained skipped. `main` has not been changed; development remains isolated on `matrixflow-native-kvm-vmm-v1`.


The hardened service seccomp allowlist explicitly permits `getitimer` and `setitimer` for the KVM_RUN wall-clock deadline handler; static profile tests assert both entries. The latest workflow will re-run systemd unit parser validation with this tightened allowlist.

The latest CI run also verifies that the hardened service seccomp allowlist explicitly permits the `getitimer` and `setitimer` calls used by vCPU run deadlines: [run 53254750530](https://github.com/pirateal/MatrixFlow/actions/runs/53254750530), both architecture jobs successful.


## Stateful resource-lifecycle fuzzing and peer-credential runtime test — 2027-01-02

The control-dispatch libFuzzer harness now executes a successful stateful resource lifecycle on every mutation iteration. Its fake KVM shim permits VM creation and memory-slot ioctls without requiring /dev/kvm; the actual dispatcher, VMM RAM allocator, opaque backing-token ownership, slot registration/removal, busy-free protection, and VM teardown run unchanged. Each iteration asserts that guest RAM accounting returns to zero and no VM remains registered. Arbitrary fuzzed frames are then sent through the same socketpair dispatch path. The harness runs 100,000 mutations per architecture under ASan/UBSan.

The dedicated-account service runtime smoke test now also temporarily makes the Unix socket world-connectable, attempts a QUERY from the unprivileged `nobody` account, verifies the peer-credential check closes the unauthorized connection, restores mode 0600, and verifies a valid same-UID QUERY succeeds afterward. This demonstrates SO_PEERCRED enforcement independently of filesystem socket permissions.

[Run 53255753155](https://github.com/pirateal/MatrixFlow/actions/runs/53255753155) passed on Ubuntu x86-64 and ARM64 with these changes. The remaining items requiring external hosts are still real KVM execution and activation of the actual systemd unit under a running systemd manager. The accept-loop/concurrent-client fuzzing remains open.


## Concurrent client accept-loop smoke test — 2027-01-02

The dedicated-account runtime test now launches eight authorized QUERY clients concurrently against the single-threaded accept loop and asserts every client receives a valid response. This is an integration stress test, not coverage-guided fuzzing of accept/credential internals. The SO_PEERCRED unauthorized-UID rejection and subsequent authorized-client recovery are tested immediately before the concurrent cohort.

[Run 53255931815](https://github.com/pirateal/MatrixFlow/actions/runs/53255931815) passed on both x86-64 and ARM64 with the stateful lifecycle fuzzer, peer-credential rejection test, and concurrent-client cohort. The remaining non-hardware software hardening item is coverage-guided fuzzing of the outer accept loop itself.


## Accept-loop and peer-credential fuzz qualification — 2027-01-02

The daemon's single-client accept path is now isolated as `accept_one_client()`, which is the exact function called by the production accept loop. The control libFuzzer harness drives this function using real AF_UNIX abstract-namespace listening and client sockets, real `accept4`, socket timeouts, `SO_PEERCRED`, request framing, and dispatch. The fake KVM shim prevents access to host virtualization devices while allowing the independent stateful VM/RAM/slot lifecycle sequence to execute safely. Fuzzed requests are followed by VM cleanup and leak/accounting assertions. The target runs 100,000 mutations per architecture under ASan/UBSan.

The dedicated-account integration test separately proves rejection of a different UID when filesystem permissions are temporarily relaxed, successful service recovery for the authorized UID, and eight concurrent authorized QUERY clients.

[Run 53256151139](https://github.com/pirateal/MatrixFlow/actions/runs/53256151139) passed on Ubuntu x86-64 and ARM64. Coverage-guided accept-path fuzzing, stateful resource lifecycle, peer-credential rejection, and concurrent-client integration are now qualified in hosted CI. Physical KVM guest execution and actual systemd-unit activation remain external-host qualification items.


## Prototype security boundary documented — 2027-01-02

The main technical guide now explicitly states that this is an experimental prototype, not a production hypervisor; only the fixed built-in demo guest is supported; arbitrary/untrusted guest images and caller-supplied code are not supported; and the single-threaded process-wide KVM_RUN timeout must be redesigned before multithreaded operation. It also distinguishes hosted static/process-level checks from actual systemd sandbox enforcement and physical KVM qualification.


## Actual systemd activation qualification — 2027-01-02

The workflow now activates the installed unit through a running systemd manager on the hosted Ubuntu x86-64 and ARM64 runners. It verifies that the service is active, checks the protected runtime socket is a Unix socket with mode 0600, connects as the dedicated `matrixflow-vmm` UID, sends QUERY and validates the ABI response/capability bit, stops the unit, and verifies the socket is removed. The socket checks run with privilege because `RuntimeDirectoryMode=0700` intentionally prevents the unprivileged runner account from traversing the directory.

[Run 53259617511](https://github.com/pirateal/MatrixFlow/actions/runs/53259617511) passed both architecture jobs, including actual systemd unit activation. The optional physical KVM jobs were skipped because no trusted KVM-labelled self-hosted runners are registered. This qualifies the service manager activation and runtime sandbox path on hosted Ubuntu; it does not qualify actual `/dev/kvm` access or guest execution on physical KVM hardware.

## Current remaining blockers

- [ ] Physical x86-64 KVM guest execution through standalone and control-service paths.
- [ ] Physical ARM64 KVM guest execution through standalone and control-service paths.
- [ ] Two-managed-vCPU hardware E2E on both architectures.
- [ ] Verify KVM device cgroup/access policy on trusted target hosts.
- [ ] Deployment/security review before accepting any guest content beyond the fixed built-in demo.


## Status clarification — 2027-01-02

The three headline items need to be distinguished between implementation and physical-host qualification:

| Area | Implementation status | Qualification status |
|---|---|---|
| Guest RAM allocation | Implemented: VMM-owned page-aligned anonymous mappings, opaque tokens, per-VM/process quotas and cleanup | Real KVM memory-slot ioctls still require a host exposing usable /dev/kvm |
| KVM memory slots | Implemented: SET/REMOVE, GPA alignment/overflow/overlap checks, backing ownership and busy-free protection | Real ioctl path awaits a KVM-capable host; mocked and control-plane tests pass |
| Native vCPU execution | Implemented for a fixed, built-in x86-64/AArch64 test payload; managed vCPU create/run/stop and bounded KVM_RUN | Physical KVM execution awaits trusted hardware runners |
| Booting a Linux guest OS | Not implemented | Not qualified |

**Important scope correction:** the current VM_RUN_DEMO is a small bare-metal instruction test (x86-64 PIO value 42 then HLT; AArch64 MMIO write value 42). It proves the VMM can enter guest execution and validate an architecture-specific exit when KVM is available. It is not a Linux kernel boot, does not load a disk image or initramfs, and does not yet provide a general-purpose guest boot path. The fixed payload and its mock tests must not be described as a booted Linux guest.

### Next work: real Linux guest boot

1. Keep the fixed demo as a fast, deterministic KVM smoke test.
2. Add a separate guest-image boot API and image format contract; do not overload VM_RUN_DEMO or accept arbitrary host paths over the existing ABI.
3. Implement x86-64 Linux boot-protocol loading first: validate a pinned kernel image, parse its setup header, construct zeroed boot parameters and command line, place kernel/initramfs in bounded guest RAM, and initialize the documented entry state.
4. Add serial-console and shutdown/timeout handling so the guest can report a unique boot-success marker and power down cleanly.
5. Add an equivalent AArch64 Linux Image boot path with the required device-tree handoff; keep architecture-specific loaders separate.
6. Run the same pinned minimal Linux guest on trusted KVM-enabled x86-64 and ARM64 hosts. Require guest-reported boot marker, expected architecture, clean exit, and complete RAM/slot/vCPU/VM teardown.
7. Keep QEMU as the independent reference for guest-image validity and boot diagnostics, but ensure the qualification run's guest is actually entered by the native KVM VMM.

**Release gate:** do not mark real guest boot complete until a Linux kernel has reached its initramfs/userspace success marker through the native KVM control service on physical KVM hardware. Hosted CI without accessible /dev/kvm can compile and test the loader, but cannot satisfy this gate.
