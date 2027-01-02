# MatrixFlow Linux KVM Guest Boot and Benchmark

## Purpose

Boot a complete Debian 12 x86-64 Linux cloud image as a guest using QEMU with **hardware KVM acceleration**, then run real guest CPU, memory and virtual-disk benchmarks. This is a full-system guest with its own Linux kernel, root filesystem, init system, SSH service and userspace; it is not QEMU Linux-user emulation.

This first milestone uses the existing native VMM work as the KVM foundation, but deliberately uses QEMU's mature virtual-machine device model for the Linux boot. The current native MatrixFlow VMM only boots tiny architecture smoke-test payloads and does not yet provide the PC firmware, interrupt controller, virtio devices, boot protocol and device model needed for a general Linux distribution.

## Configuration

- Host: GitHub-hosted Ubuntu 24.04 x86-64 runner
- Hypervisor acceleration: QEMU `-accel kvm -enable-kvm`; the job fails rather than silently switching to TCG if KVM is unavailable
- Guest: Debian 12 generic cloud image, x86-64
- vCPUs: 2
- RAM: 2 GiB
- Disk: 8 GiB qcow2, virtio block
- Network: QEMU user networking with SSH forwarded to host loopback
- Guest tools: sysbench, GCC/build-essential, OpenSSH
- Workloads: CPU prime calculation, memory streaming, random read/write filesystem workload
- Host comparison: same sysbench CPU workload, two threads

## Run

Push to `matrixflow-linux-kvm-guest-benchmark-v1` or manually dispatch the workflow. The script requires `/dev/kvm` accessible to sudo. It downloads the Debian cloud image, creates a temporary SSH key and NoCloud seed, boots the guest, waits for cloud-init, runs benchmarks, and shuts QEMU down during cleanup.

The workflow uploads `matrixflow-linux-kvm-report.txt` and the guest serial console log.

## Interpretation and limitations

- A successful `MATRIXFLOW_LINUX_KVM_GUEST_PASS` proves that a complete Linux OS booted and ran workloads under hardware KVM.
- The host-versus-guest CPU result estimates virtualization overhead only for this specific runner and benchmark. It is not a comparison of MatrixFlow acceleration.
- Memory and disk results are guest measurements through virtio and the host's virtualized storage path; they are not bare-metal measurements.
- The first milestone does not yet load MatrixFlow inside the guest. The next milestone is to build and run the existing MatrixFlow C benchmark/runtime inside this guest, then compare conventional and MatrixFlow implementations with identical inputs and correctness checks.
- This workflow is x86-64 only. ARM64 KVM qualification should be added on a confirmed ARM64 host with accessible `/dev/kvm`.
- The native MatrixFlow VMM remains separate and is not represented as the component directly booting this Linux guest.
