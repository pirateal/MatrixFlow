# MatrixFlow Native KVM VMM — Prototype 0

**Branch:** matrixflow-native-kvm-vmm-v1  
**Status:** minimal native C prototype; x86-64 KVM execution path, ARM64 backend not implemented  
**Base:** matrixflow-hypercloud-virtualization-v1

## Objective

Add a small native C virtual-machine monitor using the Linux KVM API. This is a separate experimental engine; it does not replace QEMU, MicroVmManager, the HyperCloud worker queue, or the dashboard.

## Prototype

Source: `experiments/hypercloud/native_vmm/mf_vmm.c`

The x86-64 backend opens `/dev/kvm`, checks the KVM API version, creates a VM and one vCPU, allocates a 4 KiB guest-memory region, loads a fixed real-mode guest program, and executes it with `KVM_RUN`. The guest emits a userspace PIO exit on port `0xF1` with byte value 42, then halts. The VMM validates both exits.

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
- ARM64: compiles and self-tests; ARM KVM register/exception setup is a future milestone.
- No TCG implementation in this C prototype; existing QEMU TCG tests remain the fallback.
- No modules, sysctls, bridges, ports, privileged containers or host settings are changed.
- Fixed built-in guest bytes only; no untrusted image, arbitrary QEMU flags, shell, host mounts or network devices.
- One vCPU and 4 KiB guest RAM; trusted CI experiments only.

## Qualification

Workflow: `.github/workflows/matrixflow-native-kvm-vmm.yml`. It builds and runs deterministic tests on Ubuntu x86-64 and ARM64. The x86-64 job attempts the hardware guest test only when /dev/kvm is accessible. Otherwise the runtime test is explicitly skipped, not counted as a KVM pass.

## Next milestones

1. Implement ARM64 KVM vCPU setup and a minimal guest exception/exit test.
2. Add memory-slot boundary tests, multiple PIO directions/sizes and controlled shutdown.
3. Add seccomp and a dedicated unprivileged worker process before accepting dynamic guest content.
4. Define a stable MatrixFlow VMM control ABI and integrate through the existing typed VM worker boundary.
5. Qualify on persistent physical x86-64 and ARM64 hosts with KVM enabled.
