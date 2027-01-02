# MatrixFlow Native KVM VMM — Prototype 0

**Branch:** matrixflow-native-kvm-vmm-v1  
**Status:** minimal native C prototype; x86-64 PIO and ARM64 MMIO guest execution backends implemented; hardware KVM runtime qualification pending  
**Base:** matrixflow-hypercloud-virtualization-v1

## Objective

Add a small native C virtual-machine monitor using the Linux KVM API. This is a separate experimental engine; it does not replace QEMU, MicroVmManager, the HyperCloud worker queue, or the dashboard.

## Prototype

Source: `experiments/hypercloud/native_vmm/mf_vmm.c`

The x86-64 backend opens `/dev/kvm`, checks the KVM API version, creates a VM and one vCPU, allocates a three-page host arena and registers two discontiguous 4 KiB guest RAM slots, loads a fixed real-mode guest program, and executes it with `KVM_RUN`. The guest emits a userspace PIO exit on port `0xF1` with byte value 42, then halts. The VMM validates both exits.

The ARM64 backend queries `KVM_ARM_PREFERRED_TARGET`, initializes one vCPU with `KVM_ARM_VCPU_INIT`, sets PC/PSTATE and general-purpose registers through `KVM_SET_ONE_REG`, and executes a fixed AArch64 program. It registers RAM at guest physical addresses 0 and 8192, deliberately leaving the 4096 page unmapped. The guest stores the value 42 to that gap; the VMM validates the resulting `KVM_EXIT_MMIO` address, direction, width and payload.

This is a minimal VMM proof, not a general-purpose hypervisor. It does not boot Linux, implement general virtual devices, provide guest networking, support multiple vCPUs, or isolate hostile guests.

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

Added `mf_vmm_control.c`, a small Unix-domain control service using the version-2 ABI, plus `native_vmm_client.py` for the typed Python worker. The socket is created with mode 0600, refuses to replace an existing path, and on Linux accepts only clients with the same effective UID (`SO_PEERCRED`). Messages are fixed-size ABI records; partial messages are rejected by closing the connection.

The implemented operations are `QUERY`, `VM_CREATE`, and `VM_DESTROY`. QUERY reports architecture, memory-slot support, the maximum slot count, and whether the process can open a compatible `/dev/kvm`. VM_CREATE opens and validates the KVM API, creates an empty KVM VM descriptor, and returns a VMM-assigned opaque handle. VM_DESTROY validates that handle and closes the VM and its KVM descriptor. The service owns up to 64 empty VM objects and destroys all remaining objects during graceful shutdown. Commands for memory slots and vCPUs remain unsupported until their backing-memory and execution ownership paths are implemented. The Python client validates the complete response header and reserved fields.

`VmWorkerExecutor` now accepts an optional `native_vmm_socket` and exposes `native_vmm_status()`. This is capability discovery only. Existing VM create/restore/stop operations still use the QEMU-backed `MicroVmManager`; no native VM lifecycle is claimed yet. The local IPC protocol is same-host and uses the host ABI byte order; it is not a network transport.

The control tests launch the real C service, verify the socket permissions, send a versioned QUERY from Python, and check the returned capability/slot values. They also exercise VM create/destroy when KVM is available, verify that unavailable KVM is reported as a clean error, reject unknown VM handles, protect pre-existing filesystem paths, and check missing-socket handling.

## VM-owned guest RAM and memory slots — 2027-01-02

The local control service now owns guest RAM allocations. `RAM_ALLOC` takes a VM handle and page-multiple size and returns a VMM-generated opaque token; `RAM_FREE` releases that token only when no memory slot references it. No host virtual address crosses the ABI. The initial resource policy limits a VM to 32 backing allocations and 256 MiB total guest RAM.

The memory-slot message is now VM-scoped and includes the opaque backing token. `MEMORY_SLOT_SET` validates the VM, token ownership, slot bounds, allocation length, page alignment, GPA overflow, duplicate slot use, and overlap with existing guest ranges before issuing `KVM_SET_USER_MEMORY_REGION`. `MEMORY_SLOT_REMOVE` unregisters the slot. A backing allocation cannot be freed while registered. VM destruction closes the KVM VM fd before releasing all backing mappings.

The Python client exposes `allocate_ram`, `free_ram`, `set_memory_slot`, and `remove_memory_slot`. The capability-gated integration test exercises these operations on a KVM-enabled host. GitHub-hosted x86-64 and ARM64 runners still lack usable `/dev/kvm`, so the actual KVM memory-slot ioctls have not yet been hardware-qualified. This milestone is the memory-control plane; vCPU creation and execution through the same control service remain the next implementation step.

## Control-managed guest execution — 2027-01-02

The control ABI now includes `VM_RUN_DEMO`. On a KVM-enabled host, the C service executes the fixed demonstration guest inside the VM object created through that same control socket. It allocates one page of VMM-owned RAM, registers guest physical address zero, creates and initializes a vCPU, maps the KVM run structure, runs the guest with a bounded exit loop, validates the expected architecture-specific exit, unregisters the slot, releases the backing, and closes the vCPU.

- x86-64: validates PIO OUT to port `0xF1` carrying value 42, followed by HLT.
- AArch64: validates a 64-bit MMIO write of value 42 to the first unmapped guest physical page.
- The Python client exposes `run_demo_guest(vm_id)` and validates the returned value and exit count.
- The end-to-end test now uses the managed VM/control socket path rather than a separate standalone VM.

This is a bounded fixed guest only. It does not accept arbitrary guest code, disk images, host paths, or guest networking. A reusable multi-vCPU lifecycle API remains future work. The complete control → VM → RAM → vCPU → guest exit path is implemented in code, but actual hardware execution remains unqualified because GitHub-hosted runners have no usable `/dev/kvm`.

## Next milestones

1. Extend the owned VM object with guest-memory backing allocations and validated memory-slot set/remove commands, including rollback on every partial failure.
2. Add vCPU create/run/stop commands and structured exit results; keep unsupported commands fail-closed.
3. Add worker-side opt-in routing only after the complete native lifecycle is implemented and qualified.
4. Add worker-side opt-in routing for a deliberately restricted native guest profile, retaining QEMU as the default until hardware qualification.
5. Add seccomp and a dedicated unprivileged worker process before accepting dynamic guest content.
6. Exercise additional vCPU error, interrupt and shutdown paths.
7. Qualify on persistent physical x86-64 and ARM64 hosts with KVM enabled.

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

Added `mf_vmm_abi.h` as a pointer-free, fixed-width control-message contract for a future local worker transport. Version 1 defines a common message header, generic requests/results, memory-slot operations, vCPU state messages, command identifiers and capability bits. Opaque object and backing tokens are integers rather than process-local pointers. Compile-time assertions lock the structure sizes and important field offsets across x86-64 and ARM64. The ABI is defined and validated but is not yet wired into a running IPC endpoint or HyperCloud worker.

`test_abi.c` verifies valid messages and rejects invalid magic, version, header size, structure size, command, flags, reserved fields and null headers. **Run:** [53246358343](https://github.com/pirateal/MatrixFlow/actions/runs/53246358343) — both architecture jobs passed strict compilation, KVM mock tests, ABI tests and architecture self-tests. Real KVM device access remained unavailable.


The version-2 ABI also now validates memory-slot message semantics: slot range, reserved flags, nonzero opaque backing token, page-size power-of-two, guest-address and length alignment, nonzero length, and guest-address overflow. The ABI tests cover malformed slot messages on both architectures. **Run:** [53246585751](https://github.com/pirateal/MatrixFlow/actions/runs/53246585751) — x86-64 and ARM64 jobs passed.


The native VMM mock qualification now also runs under AddressSanitizer and UndefinedBehaviorSanitizer, with leak detection and halt-on-error enabled. Both x86-64 and ARM64 sanitized executions passed in [run 53246684987](https://github.com/pirateal/MatrixFlow/actions/runs/53246684987); no sanitizer or undefined-behavior diagnostics were emitted. Hardware KVM remained unavailable to these hosted jobs.


## Native control endpoint qualification — 2027-01-02

The local ABI is now exercised end-to-end between the compiled C Unix-socket service and the Python client. The test verifies a successful QUERY response, the 0600 socket mode, the memory-slot capability and the advertised slot limit. The HyperCloud worker can optionally query this endpoint through `native_vmm_status()`; this does not yet change its VM execution backend. The next step is implementing lifecycle dispatch with owned KVM resources, not forwarding existing QEMU commands into the prototype.


The control service now handles SIGTERM/SIGINT by interrupting the accept loop, closing the listener and removing only the socket path it created. Responses use `MSG_NOSIGNAL` so a disconnected client cannot terminate the service with SIGPIPE. The control tests cover four cases: successful QUERY and 0600 permissions, fail-closed VM_CREATE (`-ENOTSUP`), refusal to replace an existing filesystem path, and clean handling of a missing socket. The shutdown test also verifies that the owned socket is removed.

**Two-architecture control qualification:** [GitHub Actions run 53247796410](https://github.com/pirateal/MatrixFlow/actions/runs/53247796410) — x86-64 and ARM64 both passed strict compilation, the existing KVM mock/ABI/sanitizer tests, and all four Python↔C control-service tests. Actual KVM execution was skipped on both hosted runners because usable `/dev/kvm` was not exposed.


## Native VM descriptor lifecycle — 2027-01-02

The control server now implements `VM_CREATE` and `VM_DESTROY`. VM_CREATE opens `/dev/kvm`, checks the KVM API version, issues `KVM_CREATE_VM`, and returns an opaque non-zero handle. VM_DESTROY accepts only a currently-owned handle and closes both descriptors. The service uses a bounded 64-entry registry and destroys remaining VM objects during orderly shutdown. The Python client exposes `create_vm()` and `destroy_vm()`. `VmWorkerExecutor` also exposes explicitly named `native_vmm_create_empty_vm()` and `native_vmm_destroy_empty_vm()` methods when configured with the local socket. These methods manage only empty VM descriptors; normal guest launch/stop remains on the QEMU path.

These commands create an **empty VM object only**. No guest RAM is registered and no vCPU is created or run by these control operations yet. On hosts without usable KVM, create returns the underlying negative errno and does not fabricate a successful VM. The tests conditionally exercise the real create/destroy path where KVM is available and always test rejection of unknown handles.


**VM descriptor lifecycle CI:** [Run 53248220703](https://github.com/pirateal/MatrixFlow/actions/runs/53248220703) passed on Ubuntu x86-64 and ARM64. Both jobs compiled the control server with strict warnings, passed the KVM mock/ABI/sanitizer suite, and passed all five Python↔C control tests, including capability-gated VM create/destroy and invalid-handle rejection. The hosted runners did not expose usable `/dev/kvm`, so the real KVM VM_CREATE ioctl path was not executed in this run.


The typed HyperCloud worker now has explicit opt-in wrappers for creating and destroying these empty native VM descriptors. This establishes the worker-to-VMM lifecycle control path without silently switching existing QEMU-backed guest operations.


The control ABI version is now 2. This intentionally marks the VM-scoped memory-slot message layout and new RAM/guest-execution commands as incompatible with the earlier version-1 draft; the C server and Python client are updated together.

## HyperCloud worker opt-in — 2027-01-02

`VmWorkerExecutor.native_vmm_run_demo_guest()` now exposes the fixed control-managed demo to the HyperCloud worker. It creates a native VM, runs the fixed guest through the local VMM control service, and destroys the VM after success; on guest failure it attempts teardown before propagating the error. Focused worker tests cover success, failure cleanup, and an unconfigured endpoint. QEMU remains the default for normal worker operations until real hardware KVM qualification is complete.

