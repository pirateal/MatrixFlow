# MatrixFlow Multi-Operating-System KVM Qualification

## Objective

Test whether MatrixFlow's Linux guest execution foundation is portable across mainstream Linux distributions before adding the MatrixFlow worker runtime. This is an OS compatibility and baseline qualification, not a MatrixFlow performance claim.

## Test matrix

Each OS runs as a separate full-system x86-64 guest under QEMU with hardware KVM acceleration on an Ubuntu 24.04 GitHub-hosted runner.

| Guest | Image | Initial login |
|---|---|---|
| Debian 12 | Official Debian Bookworm generic cloud image | debian |
| Ubuntu 24.04 LTS | Official Ubuntu Noble server cloud image | ubuntu |
| Fedora Cloud 45 | Official Fedora Cloud Base qcow2 | fedora |

All guests receive 2 vCPUs, 2 GiB RAM, an 8 GiB qcow2 virtual disk, virtio block/network devices, cloud-init provisioning, SSH access and a temporary unique SSH key. Fedora's downloaded image is checked against the SHA-256 published by the Fedora Project. Every image's computed SHA-256 is recorded in its report.

## Qualification checks

For each OS the workflow must:
1. Verify host `/dev/kvm` access and launch QEMU explicitly with `-accel kvm` (no TCG fallback).
2. Download and boot the distribution's official cloud image.
3. Complete cloud-init, create/configure the test user and establish SSH access.
4. Report OS release, kernel, virtual CPU/hypervisor identity and compiler/sysbench versions.
5. Run identical guest CPU, memory-write and virtio filesystem tests.
6. Run the same CPU baseline on the host runner.
7. Upload the benchmark report and serial console log, including on failure where possible.

The tests use the same vCPU/RAM/disk settings and workload duration. They are useful for boot, cloud-init, package, kernel, virtio and toolchain compatibility. They are not a rigorous cross-distribution performance ranking: image builds, package versions, first-boot activity and shared-host scheduling can affect results. Repeat runs are needed for performance conclusions.

## Why test multiple operating systems?

The goal is to avoid coupling MatrixFlow to one Linux distribution. A worker runtime should ideally build and operate on a stable Linux ABI and a small set of documented system dependencies. Debian/Ubuntu provide a closely related APT/glibc environment; Fedora adds a distinct RPM/DNF and SELinux-oriented environment. If all three boot and run the same native workload, we gain evidence for a portable Linux worker design.

## MatrixFlow runtime and OS boundary

The first runtime milestone is **not** a new MatrixFlow operating system or kernel. It means compiling/installing MatrixFlow's native worker and execution components as ordinary processes/services inside the guest OS. Linux continues to own boot, scheduling, memory protection, filesystems, networking, drivers and device access. MatrixFlow owns its higher-level task model: worker registration, routing, leases, dispatch, FP4/tensor/native workloads, telemetry and coordination.

A separate MatrixFlow kernel is a possible long-term research track, but it would require boot support, CPU/architecture bring-up, memory management, interrupts, scheduler, drivers (virtio, storage, network), filesystem, security and userspace ABI. It is not needed to coordinate multiple resources. The near-term recommended design is a MatrixFlow control plane and worker runtime on Linux, with Linux/KVM managing isolation and hardware access. MatrixFlow can allocate and coordinate multiple guests and hosts through explicit resource discovery and scheduling interfaces without replacing the host kernel.

## Pass criteria

A guest passes only when the full OS boots under verified KVM, cloud-init finishes, SSH works, the OS/kernel/toolchain are recorded, all three guest benchmarks complete, and artifacts upload. Any image URL, checksum, boot, provisioning, package or benchmark failure is reported separately; no OS is assumed to have passed before its workflow job completes.

## Workflow

`.github/workflows/matrixflow-multi-os-kvm.yml`

## Scope and safety

This workflow uses temporary GitHub-hosted runners, temporary guest disks and per-job SSH keys. It does not expose SSH externally, persist guest disks, alter the runner's host networking or kernel, or merge changes into main.
