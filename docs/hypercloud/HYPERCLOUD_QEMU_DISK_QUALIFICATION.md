# MatrixFlow HyperCloud QEMU Virtio-Disk Qualification

**Date:** 2027-01-01  
**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Workflow run:** [53136395467](https://github.com/pirateal/MatrixFlow/actions/runs/53136395467)  
**Result:** x86-64 and ARM64 passed

## Objective

Prove that a QEMU guest can access a virtual block device, write data to it, shut down, and read the same data after a fresh QEMU process starts again with the same disk image.

## Test configuration

| Property | Value |
|---|---|
| Accelerator | QEMU TCG software emulation |
| Guest vCPU | 1 |
| Guest RAM | 256 MiB |
| Virtual disk | 16 MiB raw image |
| x86 device model | `virtio-blk-pci` |
| ARM device model | `virtio-blk-device` |
| Guest filesystem | None; raw-sector test |
| Network | No guest network device |
| Host passthrough | None |
| Restart test | Two independent QEMU launches using the same disk image |

The guest initramfs checks for `/dev/vda`. On the first boot it writes a fixed marker at a known disk offset, flushes it and powers down. A second QEMU process attaches the same disk image. The guest reads the marker and emits a separate persistence-success marker before powering down.

## Results

Both architectures passed both guest launches.

### x86-64

- First boot: `MATRIXFLOW_HYPERCLOUD_DISK_WRITE_OK`
- Second boot: `MATRIXFLOW_HYPERCLOUD_DISK_PERSISTENCE_OK`
- Guest boot and poweroff confirmed on both launches.
- Approximate command-start-to-guest-marker time: 3.8 seconds per launch.

### ARM64

- First boot: `MATRIXFLOW_HYPERCLOUD_DISK_WRITE_OK`
- Second boot: `MATRIXFLOW_HYPERCLOUD_DISK_PERSISTENCE_OK`
- Guest boot and poweroff confirmed on both launches.
- Approximate command-start-to-guest-marker time: 7.2 seconds on first launch and 7.0 seconds on second.

The full workflow concluded `success` for both matrix jobs.

## What this proves

- QEMU TCG guests on both current runner architectures can use a guest-visible virtio block device.
- Guest writes survive shutdown of the first QEMU process and are readable after a second QEMU process starts with the same disk image.
- The x86 and ARM virtio block device models both work with the tested runner kernel images.
- A basic VM disk persistence primitive is viable without KVM.

## Limitations

This is a raw-sector persistence test, not an ext4 filesystem qualification or full OS installation. The disk is local to the disposable workflow job. It does not survive GitHub runner recycling. The test does not qualify distributed/shared block storage, VM migration, networking, libvirt, multiple concurrent guests or production-grade isolation.

## Next engineering step

Implement a typed, bounded QEMU microVM profile and command builder that:
- accepts only allowlisted guest architecture, CPU, memory, disk, kernel, initramfs and accelerator fields;
- never accepts arbitrary shell commands or arbitrary QEMU flags;
- defaults to no guest network;
- enforces CPU, RAM, disk and wall-clock limits;
- supports TCG now and refuses KVM unless `/dev/kvm` is actually accessible;
- offers dry-run command inspection and explicit launch;
- is tested independently before integration with the HyperCloud controller.

The controller integration remains later work. Main remains untouched; all work stays on the isolated virtualization branch.
