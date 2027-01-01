# MatrixFlow HyperCloud QEMU TCG Qualification

**Date:** 2027-01-01  
**Branch:** `matrixflow-hypercloud-virtualization-v1`  
**Workflow run:** [53136108838](https://github.com/pirateal/MatrixFlow/actions/runs/53136108838)  
**Commit:** `3e803b54f063f4ad2e71ded6c38abfdf11e28c50`  
**Result:** both architecture jobs passed

## What was proven

A separate same-architecture Linux guest kernel booted under QEMU's TCG software CPU emulator on both existing GitHub-hosted Ubuntu runner types:
- Ubuntu 24.04 x86-64 using `qemu-system-x86_64`.
- Ubuntu 24.04 ARM64 using `qemu-system-aarch64`.

Each guest used:
- QEMU TCG explicitly selected with `accel=tcg`; no KVM acceleration.
- One virtual CPU and 256 MiB guest RAM.
- The runner's same-architecture Linux kernel image copied into a disposable temporary directory.
- A generated, compressed newc initramfs with a static BusyBox userspace.
- No guest network device, no host filesystem passthrough, and no persistent guest disk.
- A serial-console boot marker followed by a guest-initiated poweroff.
- A 90-second timeout and cleanup of temporary guest files.

## Evidence

The workflow completed successfully:
- x86-64: job passed; guest printed `MATRIXFLOW_HYPERCLOUD_GUEST_BOOT_OK`, reported `GUEST_ARCH=x86_64`, and powered down.
- ARM64: job passed; guest printed `MATRIXFLOW_HYPERCLOUD_GUEST_BOOT_OK`, reported `GUEST_ARCH=aarch64`, and powered down.

Approximate command-start-to-guest-marker wall time in this CI run:
- x86-64: 2.7 seconds.
- ARM64: 6.9 seconds.

These are smoke-test timings for a tiny initramfs guest, not a VM performance benchmark or a general-purpose OS boot comparison. They include hosted-runner and CI variability.

Artifacts retained for seven days:
- `hypercloud-qemu-tcg-x86_64`
- `hypercloud-qemu-tcg-aarch64`

## What this does and does not prove

**Proven:** QEMU can execute a separate same-architecture Linux guest kernel and BusyBox userspace under software emulation within both existing runner environments. The guest runs separately from the host process and can execute its own userspace and shut down.

**Not yet proven:**
- KVM/hardware-accelerated virtualization. Earlier qualification found inaccessible `/dev/kvm` on x86-64 and no `/dev/kvm` on ARM64.
- A complete installable Ubuntu/Alpine guest with a persistent virtual disk.
- libvirt-managed VM lifecycle.
- guest networking, virtual switches, NAT, or HyperCloud overlay integration.
- long-running VMs, persistence across cycling runners, multi-VM density, or production isolation.
- cross-architecture guest execution or migration.

This is an initial guest-kernel/initramfs qualification, not yet a production VM service or a full Linux distribution installation.

## Engineering notes

The CI iterations uncovered and corrected several practical issues:
- runner kernel images in `/boot` require a temporary readable copy for QEMU;
- ARM QEMU's default device/firmware behavior must be constrained; `-nodefaults` keeps this smoke test device-minimal;
- initramfs applet symlinks must be relative to the guest's `/bin/busybox`, not absolute host paths such as `/usr/bin/busybox`;
- GNU cpio normalizes leading `./` in its listing, so the listing is diagnostic rather than a brittle path assertion.

The final script uses a bounded, no-network, no-disk, same-architecture guest and leaves the existing HyperCloud worker services unchanged.

## Next milestones

1. Build a small disk-backed Linux guest image for each architecture, with verified guest block-device support.
2. Boot from a virtual disk and verify a guest-written data marker survives a QEMU stop/start within the same job.
3. Add a typed VM profile and QEMU command builder; do not expose arbitrary QEMU arguments or shell execution through the controller.
4. Add a worker-local, opt-in lifecycle adapter with CPU/RAM/disk/time limits and idempotent start/stop/status.
5. Only then investigate libvirt integration and HyperCloud scheduling.

## Main-branch protection

All changes remain on `matrixflow-hypercloud-virtualization-v1`. No changes were made to `main`; no pull request or merge was created.
