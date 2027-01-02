# MatrixFlow Native KVM VMM — Prototype 0

**Branch:** matrixflow-native-kvm-vmm-v1  
**Status:** minimal native C prototype; x86-64 PIO and ARM64 MMIO guest execution backends implemented; hardware KVM runtime qualification pending  
**Base:** matrixflow-hypercloud-virtualization-v1

## Prototype security boundary and deployment status

**This implementation is an experimental VMM prototype, not a production hypervisor.** It currently executes only the fixed, built-in architecture-specific demonstration guest. It does not accept arbitrary guest images, caller-supplied guest code, or configurable initial CPU register state. Do not use it to run untrusted guest content or expose its control socket to untrusted users.

The control service is intentionally single-threaded and uses a process-wide `ITIMER_REAL` deadline to bound `KVM_RUN`. That timeout mechanism must be replaced with per-vCPU cancellation before any multithreaded service design. The Unix control socket is restricted to the daemon UID and checks Linux peer credentials; this is local access control, not a substitute for a full multi-tenant isolation boundary.

The supplied systemd unit is a hardening profile. Static parsing and hosted process-level tests do not, by themselves, prove that the kernel enforces every sandbox/device restriction on a deployment host. The unit must be activated and inspected under a real systemd manager on both target architectures, and real KVM guest execution must pass on trusted KVM-enabled hosts, before considering operational deployment. Hosted GitHub Actions without `/dev/kvm` do not qualify the hardware execution path.

## Objective

Add a small native C virtual-machine monitor using the Linux KVM API. This is a separate experimental engine; it does not replace QEMU, MicroVmManager, the HyperCloud worker queue, or the dashboard.

## Prototype

Source: `experiments/hypercloud/native_vmm/mf_vmm.c`

The x86-64 backend opens `/dev/kvm`, checks the KVM API version, creates a VM and one vCPU, allocates a three-page host arena and registers two discontiguous 4 KiB guest RAM slots, loads a fixed real-mode guest program, and executes it with `KVM_RUN`. The guest emits a userspace PIO exit on port `0xF1` with byte value 42, then halts. The VMM validates both exits.

The ARM64 backend queries `KVM_ARM_PREFERRED_TARGET`, initializes one vCPU with `KVM_ARM_VCPU_INIT`, sets PC/PSTATE and general-purpose registers through `KVM_SET_ONE_REG`, and executes a fixed AArch64 program. It registers RAM at guest physical addresses 0 and 8192, deliberately leaving the 4096 page unmapped. The guest stores the value 42 to that gap; the VMM validates the resulting `KVM_EXIT_MMIO` address, direction, width and payload.

This is a minimal VMM proof, not a general-purpose hypervisor. It does not boot Linux, implement general virtual devices, provide guest networking, accept arbitrary guest code, or isolate hostile guests. The control service can manage up to 16 vCPUs per VM for the fixed demonstration guest.

## Commands

```bash
cd experiments/hypercloud/native_vmm
make
make test
./build/mf-vmm --probe
./build/mf-vmm --run
```

`--run` requires Linux and usable KVM. Exit code 77 means hardware KVM or the current architecture backend is unavailable.

## Architecture and safety

- x86-64: initial KVM vCPU execution prototype.
- ARM64: native vCPU setup and a bounded MMIO-exit guest test are implemented; actual KVM execution still requires an ARM64 host exposing `/dev/kvm`.
- No TCG implementation in this C prototype; existing QEMU TCG tests remain the fallback.
- No modules, sysctls, bridges, ports, privileged containers or host settings are changed.
- Fixed built-in guest bytes only; no untrusted image, arbitrary QEMU flags, shell, host mounts or network devices.
- One vCPU and two discontiguous 4 KiB guest RAM slots (with one unmapped page between them); trusted CI experiments only.

## Qualification

Workflow: `.github/workflows/matrixflow-native-kvm-vmm.yml`. It builds and runs deterministic tests on Ubuntu x86-64 and ARM64. `test_mock_kvm.c` substitutes a bounded KVM userspace interface and verifies the VMM ioctl lifecycle and guest-exit validation on both architectures without requiring the KVM device. Both architecture jobs additionally attempt their native hardware guest test only when `/dev/kvm` is accessible. The mocked test is not counted as hardware execution; unavailable hardware runtime is explicitly skipped.

## Local control endpoint — 2027-01-02

Added `mf_vmm_control.c`, a Unix-domain control service using the pointer-free version-2 ABI, plus `native_vmm_client.py`. The socket is mode 0600, Linux peer credentials restrict clients to the same effective UID, client reads/writes have bounded timeouts, and shutdown removes the socket path only if its device/inode still matches the socket created by this service. Responses use `MSG_NOSIGNAL`.

Implemented operations:

- `QUERY`: reports architecture, KVM availability and supported memory-slot count.
- `VM_CREATE` / `VM_DESTROY`: create and destroy bounded, VMM-owned KVM VM objects.
- `RAM_ALLOC` / `RAM_FREE`: allocate page-aligned anonymous RAM inside the VMM and return opaque VM-scoped tokens; host pointers never cross the ABI.
- `MEMORY_SLOT_SET` / `MEMORY_SLOT_REMOVE`: register and remove guest RAM with `KVM_SET_USER_MEMORY_REGION`, validating ownership, bounds, alignment, overlap and lifetime.
- `VM_RUN_DEMO`: run the fixed built-in architecture-specific guest through a vCPU created by the control service, then validate its PIO/MMIO exit and tear down the temporary vCPU/RAM resources.

Limits include 64 managed VMs, 32 backing allocations per VM, 256 MiB guest RAM per VM and 1 GiB guest RAM process-wide. A backing cannot be freed while registered in a memory slot. VM teardown closes the VM fd before unmapping its owned RAM. The service is single-client-at-a-time and this is a same-host IPC protocol, not a network transport.

The Python client exposes query, VM lifecycle, RAM, slot and fixed-demo execution methods. The HyperCloud worker has an explicit opt-in `native_vmm_run_demo_guest()`; normal worker create/restore/stop still use QEMU. The native path does not accept arbitrary guest code, disk images, host paths, mounts, or networking.

## VM-owned guest RAM and memory slots — 2027-01-02

The local control service now owns guest RAM allocations. `RAM_ALLOC` takes a VM handle and page-multiple size and returns a VMM-generated opaque token; `RAM_FREE` releases that token only when no memory slot references it. No host virtual address crosses the ABI. The initial resource policy limits a VM to 32 backing allocations and 256 MiB per VM and 1 GiB total guest RAM across the VMM process.

The memory-slot message is now VM-scoped and includes the opaque backing token. `MEMORY_SLOT_SET` validates the VM, token ownership, slot bounds, allocation length, page alignment, GPA overflow, duplicate slot use, overlap with existing guest ranges, and repeated use of one backing token across slots before issuing `KVM_SET_USER_MEMORY_REGION`. `MEMORY_SLOT_REMOVE` unregisters the slot. A backing allocation cannot be freed while registered. VM destruction closes the KVM VM fd before releasing all backing mappings.

The Python client exposes `allocate_ram`, `free_ram`, `set_memory_slot`, and `remove_memory_slot`. The capability-gated integration test exercises these operations on a KVM-enabled host. GitHub-hosted x86-64 and ARM64 runners still lack usable `/dev/kvm`, so the actual KVM memory-slot ioctls have not yet been hardware-qualified. The memory-control plane is used by both the fixed `VM_RUN_DEMO` command and the separately managed vCPU lifecycle described below.

## Control-managed guest execution — 2027-01-02

The control ABI now includes `VM_RUN_DEMO`. On a KVM-enabled host, the C service executes the fixed demonstration guest inside the VM object created through that same control socket. It allocates one page of VMM-owned RAM, registers guest physical address zero, creates and initializes a vCPU, maps the KVM run structure, runs the guest with a bounded exit loop, validates the expected architecture-specific exit, unregisters the slot, releases the backing, and closes the vCPU.

- x86-64: validates PIO OUT to port `0xF1` carrying value 42, followed by HLT.
- AArch64: validates a 64-bit MMIO write of value 42 to the first unmapped guest physical page.
- The Python client exposes `run_demo_guest(vm_id)` and validates the returned value and exit count.
- The end-to-end test now uses the managed VM/control socket path rather than a separate standalone VM.

This is a bounded fixed guest only. It does not accept arbitrary guest code, disk images, host paths, or guest networking. A VM-scoped vCPU API is now available for the fixed built-in guest: create IDs 0–15, run each once, and stop it; a completed vCPU rejects another run. Each vCPU owns its KVM fd and `kvm_run` mapping, and VM destruction tears down any remaining active vCPUs before releasing guest RAM. This remains a fixed demonstration workload, not arbitrary guest execution. Actual hardware execution remains unqualified because GitHub-hosted runners have no usable `/dev/kvm`.

## Next milestones

1. Add general guest memory loading, initial register-state configuration and structured exit reporting beyond the fixed demonstration program.
2. Add explicit wall-clock cancellation and broader coverage-guided protocol fuzzing.
3. Add seccomp and a dedicated unprivileged worker process before accepting any dynamic guest content.
4. Qualify actual KVM execution on persistent physical x86-64 and ARM64 hosts using the opt-in self-hosted workflow.
5. Keep QEMU as the default worker backend until hardware qualification and operational hardening are complete.

## First CI qualification — 2027-01-02

**Run:** [53244318469](https://github.com/pirateal/MatrixFlow/actions/runs/53244318469)  
**Result:** successful on both Ubuntu x86-64 and ARM64.

| Check | x86-64 | ARM64 |
|---|---|---|
| Strict C11 compile with `-Wall -Wextra -Werror -pedantic` | PASS | PASS |
| Native executable architecture | x86-64 ELF | AArch64 ELF |
| Deterministic self-test | PASS | PASS |
| KVM API probe | Device open denied | `/dev/kvm` absent |
| Actual KVM guest execution | SKIPPED — no permission | SKIPPED — no device |

The first CI attempt caught an x86-only strict compiler warning in the cleanup path. That warning was corrected and the complete two-architecture workflow was rerun successfully. The successful run proves that the native C source builds cleanly for both architectures; it does **not** prove hardware guest execution. A persistent KVM-enabled physical host is still required for that.



## Native ARM64 backend — 2027-01-02

The ARM64 implementation now uses the KVM ARM vCPU lifecycle and one-register ABI. It compiles as a native AArch64 executable in CI with strict warnings enabled. The guest writes the sentinel value 42 to the first unmapped guest physical address and expects a userspace MMIO exit. The CI workflow now attempts the runtime smoke test on both x86-64 and ARM64 whenever the runner exposes accessible `/dev/kvm`.

The qualification run after this implementation is [53244615356](https://github.com/pirateal/MatrixFlow/actions/runs/53244615356). Both architecture builds and deterministic tests passed. Runtime was skipped on x86-64 because opening `/dev/kvm` returned permission denied, and on ARM64 because `/dev/kvm` was absent. Thus ARM64 backend compilation is qualified, but guest execution remains unverified until a KVM-enabled ARM host is available.

The updated two-architecture workflow, including conditional ARM64 runtime execution, passed on the final documented source revision in [run 53244704724](https://github.com/pirateal/MatrixFlow/actions/runs/53244704724). The AArch64 executable was built successfully, but runtime remained skipped because that runner had no `/dev/kvm`; x86-64 runtime remained skipped because access was denied.


## Deterministic mocked-KVM qualification — 2027-01-02

Added `experiments/hypercloud/native_vmm/test_mock_kvm.c`. It supplies controlled responses for KVM device open, VM/vCPU creation, memory registration, register setup, vCPU run exits and cleanup. The x86-64 test drives the VMM through PIO value 42 followed by HLT. The ARM64 test drives the VMM through the expected 64-bit MMIO write of value 42 at guest physical address 4096. This exercises the VMM control flow and exit validation without claiming that a hardware hypervisor ran.

**Run:** [53244926744](https://github.com/pirateal/MatrixFlow/actions/runs/53244926744) — both x86-64 and ARM64 jobs passed strict compilation, self-tests and mocked KVM execution. The real KVM device tests were still skipped on both GitHub runners (x86-64 permission denied; ARM64 device absent).


## Multiple guest RAM slots — 2027-01-02

The native VMM now registers two discontiguous 4 KiB guest RAM slots: slot 0 at guest physical address 0 and slot 1 at address 8192. The page at address 4096 remains unmapped, which is intentional for the ARM64 guest's MMIO-exit demonstration. Host backing storage is a three-page arena; only the two RAM pages are registered. A shared validator rejects invalid slot indices, zero or unaligned regions, unaligned host addresses and address-range overflow before issuing `KVM_SET_USER_MEMORY_REGION`.

The mocked KVM harness now verifies both registrations, including slot number, guest address, page size and host alignment. It confirms the guest-exit tests still pass on x86-64 and ARM64. **Run:** [53245415517](https://github.com/pirateal/MatrixFlow/actions/runs/53245415517) — both jobs passed; real hardware KVM remained unavailable on the GitHub runners.


## Negative-exit and multi-slot qualification — 2027-01-02

The mock harness now runs both valid and deliberately malformed guest-exit cases. On x86-64 it changes the expected PIO port and verifies the VMM rejects the exit. On ARM64 it changes the MMIO payload from 42 to 43 and verifies the VMM rejects the write. Both cases also assert that the two discontiguous memory slots were registered with the expected guest addresses, page size and aligned host backing. The memory-region self-test covers the slot limit, page alignment, zero-sized regions and guest/host address overflow.

**Run:** [53245569116](https://github.com/pirateal/MatrixFlow/actions/runs/53245569116) — both architecture jobs passed, including the expected rejection cases. Hardware KVM remained unavailable in the runner environment.


## Run-mapping and malformed-exit hardening — 2027-01-02

The x86-64 PIO handler now validates the KVM-provided I/O data offset against the mapped `kvm_run` length before dereferencing it. Both architecture backends reject a vCPU run mapping smaller than `struct kvm_run` before attempting `KVM_RUN`. The mock suite injects a PIO data offset of `UINT64_MAX` on x86-64, an invalid MMIO width on ARM64, and a too-small run mapping on both architectures; all must be rejected without running the vCPU or reading outside the mapping.

**Run:** [53245983871](https://github.com/pirateal/MatrixFlow/actions/runs/53245983871) — strict builds and deterministic tests passed on x86-64 and ARM64. Actual hardware KVM remains unavailable in these hosted jobs.


## Cleanup-path qualification — 2027-01-02

The mocked KVM harness now counts descriptor closes and memory unmaps. It asserts that the vCPU, VM and KVM descriptors are closed on all exercised paths, that both mappings are unmapped after normal execution and guest-exit failures, and that the guest arena is still unmapped when an undersized `kvm_run` mapping is rejected before the run mapping is created.

**Run:** [53246200751](https://github.com/pirateal/MatrixFlow/actions/runs/53246200751) — x86-64 and ARM64 strict builds, guest-path simulations, malformed-exit rejection, run-mapping bounds and cleanup checks all passed. Real KVM execution remains explicitly skipped because the hosted runners do not expose usable `/dev/kvm`.


## Versioned control ABI — 2027-01-02

Added `mf_vmm_abi.h` as a pointer-free, fixed-width local control contract. ABI version 2 defines the common message header, generic requests/results, VM-scoped memory-slot messages, vCPU result records, command identifiers and capability bits. Opaque VM and backing tokens are integers, never process-local pointers. Compile-time assertions lock structure sizes and important offsets across x86-64 and ARM64. `test_abi.c` rejects malformed headers and invalid memory-slot messages. The earlier version-1 draft was intentionally superseded when the VM-scoped memory-slot layout and lifecycle commands were added.


The version-2 ABI also now validates memory-slot message semantics: slot range, reserved flags, nonzero opaque backing token, page-size power-of-two, guest-address and length alignment, nonzero length, and guest-address overflow. The ABI tests cover malformed slot messages on both architectures. **Run:** [53246585751](https://github.com/pirateal/MatrixFlow/actions/runs/53246585751) — x86-64 and ARM64 jobs passed.


The native VMM mock qualification now also runs under AddressSanitizer and UndefinedBehaviorSanitizer, with leak detection and halt-on-error enabled. Both x86-64 and ARM64 sanitized executions passed in [run 53246684987](https://github.com/pirateal/MatrixFlow/actions/runs/53246684987); no sanitizer or undefined-behavior diagnostics were emitted. Hardware KVM remained unavailable to these hosted jobs.


## Native control endpoint and lifecycle qualification — 2027-01-02

The control service is exercised between compiled C and the Python client. Tests cover QUERY, socket permissions, VM descriptor behavior, malformed/unknown handles, client wire encoding for guest execution and memory slots, replacement-path safety, and missing-socket behavior. The mock-control harness drives RAM allocation/free, slot registration/removal, overlap and busy-free rejection, VM teardown ordering, and the fixed guest/vCPU exit path.

The mock-control harness runs under AddressSanitizer and UndefinedBehaviorSanitizer with leak detection. It validates KVM ioctl control flow without claiming hardware execution. The end-to-end Python test uses the same managed VM and `VM_RUN_DEMO` command when KVM is available; otherwise it asserts clean unavailability.

## Native VM, RAM and vCPU lifecycle — 2027-01-02

The service owns up to 64 KVM VM objects. VM creation opens `/dev/kvm`, validates the KVM API and issues `KVM_CREATE_VM`; it returns a VMM-assigned opaque handle. VM destruction closes the VM and KVM descriptors and releases any remaining owned RAM.

The RAM and memory-slot lifecycle uses VMM-allocated anonymous mappings and opaque backing tokens. Slot registration verifies token ownership, allocation size, slot range, GPA alignment/overflow, host address overflow, duplicate slots and overlapping guest ranges before issuing KVM. Slot removal unregisters the region; free is rejected while the backing remains mapped. Teardown order is covered by deterministic mocked-KVM tests.

`VM_RUN_DEMO` allocates a RAM page, registers it, creates/initializes one vCPU, maps the KVM run structure, and runs a fixed built-in guest. x86-64 must produce PIO value 42 and HLT; AArch64 must produce an MMIO write of 42. The vCPU, slot and RAM are cleaned up on completion or error. The control API now supports up to 16 separately managed fixed-demo vCPUs per VM. `VCPU_CREATE` initializes the architecture-specific demo program and register state, `VCPU_RUN` performs a bounded exit loop and validates PIO/MMIO value 42, and `VCPU_STOP` releases the vCPU mapping and fd. A completed vCPU cannot be run again. VM destruction automatically reclaims any vCPUs left active. This is lifecycle support for the built-in demo only; caller-supplied guest programs and arbitrary register state are not supported.

**Latest two-architecture qualification:** [Run 53250297023](https://github.com/pirateal/MatrixFlow/actions/runs/53250297023) passed on Ubuntu x86-64 and ARM64. Both jobs passed strict C11 compilation, KVM mock tests, ABI tests, the control service tests, the Python client wire-encoding tests, the end-to-end capability-gated test and HyperCloud worker integration tests. The mock-control guest path passed under ASan/UBSan. Both hosted runners reported no usable `/dev/kvm`, so actual hardware guest execution was explicitly skipped. This is strong code-path qualification, not hardware KVM qualification.

## HyperCloud worker opt-in — 2027-01-02

`VmWorkerExecutor.native_vmm_run_demo_guest()` now exposes the fixed control-managed demo to the HyperCloud worker. It creates a native VM, runs the fixed guest through the local VMM control service, and destroys the VM after success; on guest failure it attempts teardown before propagating the error. Focused worker tests cover success, failure cleanup, and an unconfigured endpoint. QEMU remains the default for normal worker operations until real hardware KVM qualification is complete.



## Audit and protocol hardening — 2027-01-02

The control daemon now emits structured, bounded audit events to stderr for accepted commands, rejected commands, malformed message sizes, truncated frames, peer-credential failures and accept errors. Events include command ID, opaque VM ID and status; they do not log guest memory, tokens, paths or payload contents.

The protocol test suite sends an attacker-controlled oversized structure length, a correctly sized request with an invalid magic value, and an unknown command. It verifies the daemon rejects malformed frames without waiting for the declared oversized body, returns protocol errors where a complete frame is available, and remains responsive to a subsequent valid QUERY.

The hardware E2E test now destroys its VM in a `finally` block, including when guest execution or an assertion fails, and checks the expected architecture-specific exit count.

## Real KVM hardware runner setup

Hosted GitHub runners do not expose `/dev/kvm`. The workflow now has opt-in hardware jobs. To use them, register trusted Linux KVM hosts as repository self-hosted runners with these labels:

- x86-64: `self-hosted, linux, x64, kvm`
- ARM64: `self-hosted, linux, ARM64, kvm`

The runner service account must be able to read and write `/dev/kvm`. In Actions, run **MatrixFlow Native KVM VMM** using `workflow_dispatch` and set `run_kvm_hardware=true`. Each available architecture job checks the KVM device, builds and runs all tests, executes the standalone native guest, and executes the Python-to-control-service-to-guest path. Do not register untrusted or shared public repositories on these hosts; self-hosted runners execute repository code with the runner account's permissions.

The workflow support is implemented, but physical hardware qualification remains pending until both architecture-specific KVM hosts are actually registered and the jobs complete successfully.


## Managed multi-vCPU lifecycle — 2027-01-02

The ABI's `VCPU_CREATE`, `VCPU_RUN`, and `VCPU_STOP` commands are now implemented by the C service and Python client. Each VM supports vCPU IDs 0–15. Creation requires guest RAM registered in slot 0, installs the fixed architecture-specific demo program and initializes its CPU state. Run executes at most eight KVM exits, validates x86-64 PIO value 42 followed by HLT or ARM64 64-bit MMIO value 42, and marks the vCPU complete. A second run returns `-EALREADY`. Stop unmaps the per-vCPU `kvm_run` area and closes its descriptor. VM destruction also cleans up any vCPUs left active before closing the VM and releasing RAM.

The mock control suite creates two independent vCPUs in one VM, executes each, checks duplicate IDs and repeated-run rejection, stops both, then verifies VM destruction cleans up a third active vCPU without an explicit STOP. The Python client has dedicated wire-encoding tests. These are deterministic mocked KVM paths; real hardware qualification remains pending.


## Latest two-architecture CI — 2027-01-02

[Run 53251704985](https://github.com/pirateal/MatrixFlow/actions/runs/53251327944) passed on both Ubuntu x86-64 and ARM64 after the multi-vCPU control API, vCPU teardown tests, audit events and deterministic randomized protocol-header test were added. Each architecture passed strict compilation, native KVM mock tests, ASan/UBSan control mocks, 11 Python control/client tests, the capability-gated E2E test and three HyperCloud worker tests. The hosted runners still report KVM unavailable, and the optional self-hosted hardware jobs were skipped because no KVM-labeled self-hosted hosts were registered. This is software-path qualification only.


The latest successful run [53251704985](https://github.com/pirateal/MatrixFlow/actions/runs/53251704985) also verifies that vCPU ID 16 is rejected while IDs 0 and 1 can be independently created, run and stopped, with VM teardown reclaiming an intentionally active third vCPU in the mocked control path.


## Optional unprivileged systemd deployment profile

Added `experiments/hypercloud/native_vmm/matrixflow-native-vmm.service`. This is a deployment profile, not something CI has installed or activated. It runs the daemon as the dedicated `matrixflow-vmm` account, grants access only to `/dev/kvm` through the `kvm` supplementary group and device policy, restricts address families to Unix sockets, enables systemd's seccomp syscall filter (`SystemCallFilter`), and enables `NoNewPrivileges`, strict filesystem protection, private temporary storage, and other kernel/process hardening.

Example installation on a KVM-enabled Ubuntu host:

```bash
sudo useradd --system --home /nonexistent --shell /usr/sbin/nologin matrixflow-vmm
sudo usermod -aG kvm matrixflow-vmm
sudo install -D -m 0755 experiments/hypercloud/native_vmm/build/mf-vmm-control /usr/local/libexec/matrixflow/mf-vmm-control
sudo install -m 0644 experiments/hypercloud/native_vmm/matrixflow-native-vmm.service /etc/systemd/system/matrixflow-native-vmm.service
sudo systemctl daemon-reload
sudo systemctl enable --now matrixflow-native-vmm.service
```

The socket is created at `/run/matrixflow-vmm/control.sock` with mode 0600. The service checks peer UID, so the local worker client must run as the same dedicated `matrixflow-vmm` account. This service profile should be validated on the target Ubuntu/systemd version before deployment. It is an additional host boundary, not a claim that arbitrary guest code is safe to run.

Four static profile tests are included in `make test` to ensure the unit retains its dedicated account, KVM-only device access, AF_UNIX restriction, syscall filter and filesystem protections.


Latest full qualification including the optional systemd/seccomp service-profile tests is [run 53251704985](https://github.com/pirateal/MatrixFlow/actions/runs/53251704985): both architecture jobs passed, including 11 control/client tests, four service-profile tests and three HyperCloud worker tests. Real KVM hardware jobs were skipped because matching self-hosted KVM runners were not registered.


## ABI mutation-fuzz qualification — 2027-01-02

A deterministic one-million-iteration byte-mutation regression now exercises the ABI header and memory-slot validators. The harness checks that every accepted mutated structure still satisfies all validator invariants and runs under AddressSanitizer and UndefinedBehaviorSanitizer as part of `make test`. The two-architecture CI qualification [53252361403](https://github.com/pirateal/MatrixFlow/actions/runs/53252361403) passed with this test included. This is deterministic mutation regression coverage, not coverage-guided fuzzing; hardware KVM execution remains pending.


## vCPU run deadlines and ABI fuzzing — 2027-01-02

Each native `KVM_RUN` ioctl is now guarded by a two-second wall-clock deadline. The single-threaded control service temporarily installs a SIGALRM handler, arms ITIMER_REAL, and relies on signal interruption of KVM_RUN; timeout returns `-ETIMEDOUT`. The timer is disarmed and the prior signal action restored before returning. A mock regression intentionally blocks in the KVM_RUN shim and verifies deadline cancellation. This process-wide timer is not suitable unchanged for a future multithreaded control daemon; that evolution requires per-vCPU cancellation.

The Clang libFuzzer target `fuzz_protocol_libfuzzer.c` covers ABI header, command-size and memory-slot field validation under ASan/UBSan. The workflow runs 50,000 mutations on each architecture. It does not yet fuzz the full socket read/dispatch/VM-state machine.

The CI workflow now installs the service unit and binary into the ephemeral runner and runs `systemd-analyze verify` on both architectures. This validates unit syntax only; actual activation, KVM device permissions, service behavior and security review on dedicated target hosts remain mandatory before production use.

Latest successful qualification including the timeout and libFuzzer changes: [run 53253650180](https://github.com/pirateal/MatrixFlow/actions/runs/53253650180). Real KVM hardware execution remains pending.


## Control socket dispatcher fuzzing — 2027-01-02

In addition to the ABI validator fuzzer, `fuzz_control_server.c` now feeds arbitrary frames into the actual one-request `serve_client` parser/dispatcher over a Unix socketpair. The harness stubs KVM open/ioctl access as unavailable and checks that each iteration leaves no managed VM or guest RAM behind. CI runs 100,000 coverage-guided mutations per architecture under ASan/UBSan. Run [53253887165](https://github.com/pirateal/MatrixFlow/actions/runs/53253887165) passed on x86-64 and ARM64; libFuzzer reported 48 coverage edges and 55 features on each. The outer accept loop, peer credential path, concurrent client handling and longer stateful VM lifecycle sequences are not yet fuzzed.


## Dedicated-account service runtime smoke test — 2027-01-02

The two-architecture CI now creates the dedicated service account and KVM group, installs the VMM binary and unit, validates unit syntax with `systemd-analyze verify`, and runs the control daemon as the dedicated account outside systemd. A same-UID client successfully issues QUERY; CI verifies the socket mode is 0600 and that SIGTERM removes the owned socket. [Run 53254750530](https://github.com/pirateal/MatrixFlow/actions/runs/53254750530) passed on x86-64 and ARM64. This is a process-level service smoke test, not activation under systemd: the real systemd sandbox, device cgroup and KVM access policies still require validation on trusted target hosts.


Latest full x86-64 and ARM64 CI after the dedicated-account runtime smoke test: [run 53254750530](https://github.com/pirateal/MatrixFlow/actions/runs/53254750530), success on both architectures. Optional hardware jobs remained skipped because no trusted self-hosted KVM-labelled runners were available.


The service seccomp allowlist explicitly includes `getitimer` and `setitimer`, required by the bounded KVM_RUN wall-clock cancellation path, in addition to the system-service, network-I/O and ioctl syscall groups. Static service-profile tests enforce these entries.

Latest qualification including the explicit timer syscall seccomp allowlist: [run 53254750530](https://github.com/pirateal/MatrixFlow/actions/runs/53254750530), successful on x86-64 and ARM64.


## Systemd activation qualification — 2027-01-02

The hardened service unit has now been installed and activated through a running systemd manager in hosted CI on both Ubuntu x86-64 and ARM64. The workflow verifies the unit reaches active state, the protected `/run/matrixflow-vmm/control.sock` endpoint exists as a mode-0600 Unix socket, a client running under the dedicated `matrixflow-vmm` UID completes QUERY and receives the expected ABI capability bit, and stopping the unit removes the socket. The test inspects the mode-0700 runtime directory with privileged metadata checks; it does not weaken the service's directory permissions.

[Run 53259617511](https://github.com/pirateal/MatrixFlow/actions/runs/53259617511) passed on both architectures with actual systemd activation. This supersedes earlier notes that only static unit parsing and direct-process runtime had been tested. The hosted runners still lack usable `/dev/kvm`, so the systemd device policy has not yet been qualified against real KVM access, and no physical guest execution is claimed. Physical x86-64/ARM64 KVM runs and two-vCPU hardware E2E remain outstanding.

## Native Linux laboratory work — 2027-01-02

The separate branch `matrixflow-native-kvm-linux-lab-v1` now contains a deterministic BusyBox initramfs builder, a minimal Linux init script, a bounded MAC-learning Ethernet switch core, and a Linux TAP-backed switch daemon (`mf_vswitchd`). The daemon accepts 2–16 TAP interfaces and forwards Ethernet frames through the tested switch core. These are preparatory host-side components; they do not imply Linux kernel boot or a guest NIC is implemented.

The current Native VMM still executes only its fixed built-in demonstration payload. In particular, it does not yet parse/load a bzImage, construct Linux boot parameters and initial x86-64 page tables, implement virtio-net or another guest NIC, inject device interrupts, or connect a guest device to a TAP port. No native Linux guest-to-guest communication has been qualified. The four-guest private-LAN run documented in `NATIVE_KVM_LINUX_LAB.md` remains a QEMU reference baseline, not a Native VMM result.

The TAP daemon is an isolated Layer-2 component, not a router. It creates no host routes, addresses, bridges or firewall rules. TAP provisioning and host policy remain explicit operator actions. The next implementation gate is a real x86-64 Linux kernel boot path with serial output and a pinned initramfs; only after that should virtio-net and TAP integration be attempted.
