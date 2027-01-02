# Native KVM VMM — completion plan

Branch: `matrixflow-native-kvm-vmm-v1`  
Scope: complete the native VMM path and its HyperCloud integration without changing `main`.  
Operating rule: QEMU remains the default production worker backend until native guest boot and hardware qualification pass. Never describe mock KVM tests or a bare-metal sentinel payload as a Linux boot.

## Definition of done

A minimal Linux guest image boots through the MatrixFlow native VMM control service, reaches a unique userspace success marker, accepts a clean shutdown request, and releases all guest resources. The result is reproduced on real KVM-enabled x86-64 and AArch64 hosts. HyperCloud can create, inspect, stop, and destroy that guest through its worker interface. CI must separately report software-only, mocked, and real-hardware evidence.

## Baseline already implemented

- [x] Native C control service, versioned pointer-free Unix-socket ABI, same-UID peer validation and bounded I/O.
- [x] VMM-owned guest RAM allocation, opaque backing tokens, per-VM/process quotas and teardown.
- [x] KVM memory-slot SET/REMOVE with alignment, range, overlap, ownership and lifetime validation.
- [x] Managed vCPU create/run/stop API (up to 16 vCPUs) for a fixed architecture-specific test payload.
- [x] Bounded KVM_RUN and validated x86 PIO / ARM64 MMIO guest exits.
- [x] Mock, sanitizer, protocol-fuzz, service and HyperCloud worker tests.
- [x] Opt-in self-hosted hardware workflow for x86-64 and ARM64.
- [x] Explicit HyperCloud worker diagnostic wrapper; QEMU remains the default backend.

## Remaining work — ordered execution plan

### Phase 0 — establish reproducible baseline

- [ ] Run the complete native VMM workflow on the current branch head after this plan is committed.
- [ ] Record the exact source SHA and separate x86-64 / AArch64 results.
- [ ] Confirm the opt-in hardware jobs are skipped unless explicitly requested and require trusted self-hosted labels.
- [ ] Keep `main` untouched and do not merge or open a PR without approval.

Acceptance: strict compile, deterministic tests, mocks, ASan/UBSan, fuzz smoke tests, Python client/service tests and HyperCloud worker tests pass on both hosted architectures.

### Phase 1 — general guest memory and machine configuration

- [ ] Add a bounded VM configuration contract: vCPU count, RAM size, architecture, machine type and boot mode.
- [ ] Add a safe guest-memory write/load operation using opaque backing handles and offsets; do not expose host pointers or arbitrary host paths in the ABI.
- [ ] Add guest register-state configuration for a newly created vCPU, with architecture-specific validation.
- [ ] Separate vCPU construction from the fixed sentinel payload so the same managed vCPU lifecycle can execute a validated boot image.
- [ ] Add device model interfaces needed for boot diagnostics: serial console first, then shutdown/reset signalling.
- [ ] Add tests for invalid offsets, integer overflow, short images, alignment, register IDs, duplicate vCPU IDs and teardown after every partial failure.

Acceptance: tests can construct a VM, populate guest RAM and set a documented initial CPU state without embedding test machine code in vCPU creation.

### Phase 2 — x86-64 Linux boot path

- [ ] Implement a dedicated Linux x86 boot loader module using the Linux x86 boot protocol.
- [ ] Validate the kernel image header and supported boot protocol version before touching guest state.
- [ ] Place setup data, command line, kernel payload and optional initramfs in bounded guest RAM using a documented memory map.
- [ ] Construct zero-initialized boot parameters and populate only validated fields.
- [ ] Configure the boot CPU registers and required legacy/long-mode transition state exactly as specified by the selected boot protocol.
- [ ] Provide a minimal serial console path and a deterministic guest shutdown path.
- [ ] Boot a pinned, minimal Linux kernel plus initramfs and require a unique userspace marker.

Acceptance: the native VMM—not QEMU—enters the guest; initramfs userspace prints the expected marker and exits cleanly. QEMU may be used separately as a reference/debugging comparator.

### Phase 3 — AArch64 Linux boot path

- [ ] Implement a separate AArch64 Image loader; do not reuse x86 boot structures.
- [ ] Validate the ARM64 Image header and load address constraints.
- [ ] Build a minimal valid device tree (or use a pinned, validated DTB) describing RAM, chosen boot arguments, CPU topology and the serial device.
- [ ] Configure the AArch64 boot CPU registers, exception level and entry state according to the Linux arm64 boot protocol.
- [ ] Provide serial output and guest shutdown signalling.
- [ ] Boot a pinned ARM64 Linux kernel plus initramfs and require the same userspace success marker.

Acceptance: a real AArch64 Linux guest reaches initramfs userspace through native KVM on an ARM64 KVM host.

### Phase 4 — multi-vCPU, devices and lifecycle hardening

- [ ] Add an explicit boot CPU + secondary vCPU startup policy; initially boot one vCPU and bring up secondary CPUs only after the single-vCPU path is stable.
- [ ] Add interrupt-controller and timer support required by the chosen machine model and guest kernel configuration.
- [ ] Add virtio block only if the initramfs-only guest proves the core boot path first; keep device scope minimal.
- [ ] Add graceful shutdown, forced-stop, timeout, reset and crash reporting.
- [ ] Verify no vCPU thread/fd, run mapping, memory slot, backing mapping, VM fd or KVM fd leaks after success, timeout and guest failure.
- [ ] Review signal/timeout implementation before introducing parallel vCPU threads; the current process-wide ITIMER_REAL approach is suitable only for the current single-threaded service model.

Acceptance: repeatable start/stop/restart and full cleanup under fault injection; no claim of SMP support until secondary CPU startup and interrupt routing are tested.

### Phase 5 — HyperCloud integration

- [ ] Define a HyperCloud VM backend interface that keeps QEMU and native VMM implementations separate.
- [ ] Add native VM create/configure/boot/status/stop/destroy methods to the worker.
- [ ] Make backend selection explicit and capability-gated; never silently fall back from native KVM to QEMU after a requested native launch fails.
- [ ] Persist guest identity, image digest, architecture, resource allocation and lifecycle state in HyperCloud.
- [ ] Add worker restart/reconciliation behavior for orphaned native VMs.
- [ ] Add end-to-end HyperCloud tests using the native backend on real KVM hosts.
- [ ] Keep QEMU as the default until the native backend meets the release gates below.

Acceptance: HyperCloud can request a native guest and report truthful state transitions; failed starts are visible and all resources are reclaimed.

### Phase 6 — hardware qualification and release gates

- [ ] Register trusted, persistent self-hosted x86-64 and AArch64 runners with labels `self-hosted, linux, x64, kvm` and `self-hosted, linux, ARM64, kvm`.
- [ ] Verify each runner exposes accessible `/dev/kvm`, correct KVM API version and required architecture capabilities.
- [ ] Run memory-slot, vCPU, Linux boot, serial marker, shutdown and teardown tests on x86-64 hardware.
- [ ] Repeat the same qualification on AArch64 hardware with an ARM64 guest.
- [ ] Store logs, kernel/initramfs digests, host architecture, KVM API/capabilities and test result as workflow artifacts.
- [ ] Ensure hosted CI without `/dev/kvm` reports hardware tests as SKIPPED, never PASS.
- [ ] Conduct a security review before allowing untrusted guest images or exposing the VMM endpoint beyond the local worker.

Release gates:
1. **Native KVM smoke complete:** the fixed sentinel payload runs on real KVM hardware.
2. **Linux boot complete:** minimal Linux reaches its userspace marker through native KVM.
3. **HyperCloud integration complete:** HyperCloud manages the native guest lifecycle end-to-end.
4. **Architecture complete:** gates 1–3 pass independently on x86-64 and AArch64.
5. **Production consideration:** security review, device model, storage, networking, observability, recovery and operational tests pass. The prototype must not be called production-ready before this gate.

## Known blockers / external dependencies

- Hosted GitHub runners currently do not provide usable `/dev/kvm`; compile and mock tests cannot satisfy hardware release gates.
- The repository workflow already contains opt-in self-hosted KVM jobs, but trusted KVM-labelled runners must be registered before those jobs can execute.
- A Linux boot path is a new capability, not merely a test toggle: it requires architecture-specific kernel loading, boot state, console and shutdown support.
- A full general-purpose VM also needs device models, storage, networking, interrupt/timer handling and security hardening. The first target is deliberately a minimal initramfs-only Linux guest.

## Progress log

- 2027-01-02: Baseline reviewed. RAM allocation, memory slots and managed fixed-payload vCPU execution are implemented in source and covered by mock/software tests. Real KVM hardware qualification is still pending. Linux OS boot is not yet implemented. This plan records the ordered path to completion.
