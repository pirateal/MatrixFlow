# Native KVM VMM end-to-end completion checklist

Branch: `matrixflow-native-kvm-vmm-v1`  
Base: `matrixflow-hypercloud-virtualization-v1`  
Isolation rule: keep `main` unchanged; do not open or merge a PR without approval.

## Current verified baseline

- [x] Native C11 x86-64 and AArch64 KVM backends compile with strict warnings.
- [x] Fixed guest execution paths exist: x86-64 PIO value 42 then HLT; AArch64 MMIO write value 42.
- [x] Mock KVM tests cover guest exits, malformed exits, memory-slot validation and cleanup.
- [x] Pointer-free versioned control ABI and same-UID Unix socket service.
- [x] QUERY and empty VM descriptor create/destroy are implemented.
- [x] Python client and HyperCloud worker descriptor wrappers exist.
- [x] x86-64 and ARM64 CI passed on run [53248333528](https://github.com/pirateal/MatrixFlow/actions/runs/53248333528).
- [x] End-to-end qualification harness added: control-plane query and descriptor lifecycle are paired with the native guest execution probe.
- [ ] Physical KVM guest execution on x86-64 and ARM64: hosted GitHub runners do not expose usable `/dev/kvm`, so this remains unqualified.

## Ordered engineering work

1. [ ] **Guest RAM ownership**
   - Add VMM-owned, page-aligned anonymous RAM allocations and opaque allocation tokens.
   - Add explicit allocate/free semantics; never accept process pointers over the ABI.
   - Track allocation size, ownership, and references per VM.
2. [ ] **Memory-slot lifecycle**
   - Implement SET/REMOVE over `KVM_SET_USER_MEMORY_REGION`.
   - Validate slot bounds, page alignment, GPA overflow, overlap, backing ownership, and duplicate slot use.
   - Make failed registration rollback-safe; keep backing memory alive until slot removal / VM destruction.
3. [ ] **vCPU lifecycle**
   - Implement create, architecture-specific initial state, run, stop, and destroy.
   - Bound vCPU count and run exits; validate all KVM run-mapping offsets and exit payloads.
4. [ ] **Control-plane guest execution**
   - Add a bounded demo-guest command using VMM-owned memory and vCPU resources.
   - Return structured exit information; do not accept arbitrary guest code or host paths in the initial milestone.
5. [ ] **End-to-end hardware qualification**
   - Run query → VM create → RAM allocate → slot register → vCPU create/run → expected PIO/MMIO exit → teardown on real KVM-enabled x86-64 and ARM64 hosts.
   - Keep mock tests as unit tests, not a substitute for hardware qualification.
6. [ ] **Worker integration**
   - Replace empty-descriptor-only wrappers only after full lifecycle tests pass.
   - Keep QEMU launch as the production fallback until native guest lifecycle is qualified.
7. [ ] **Security and operations**
   - Add resource quotas, timeout/cancellation, crash cleanup, audit logging, and adversarial protocol tests.
   - Document that this prototype is not yet a production hypervisor and does not support untrusted guest images.

## Exit criteria for “end-to-end working”

A complete pass requires a real KVM host to execute the guest through the control service, observe the expected architecture-specific I/O exit, and release every vCPU, memory mapping, slot, VM fd, and KVM fd. A green hosted CI run without `/dev/kvm` proves compilation, deterministic tests, protocol behavior, and graceful capability detection only.
