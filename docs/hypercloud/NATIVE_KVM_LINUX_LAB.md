# MatrixFlow Native KVM Linux Guest Laboratory

Date: 2027-01-02  
Branch: `matrixflow-native-kvm-linux-lab-v1`  
Base: `matrixflow-native-kvm-vmm-v1` at `94566762aad237ce87dbb4382213cba384a4b31c`

## Goal

Boot independently addressable Linux guests using the MatrixFlow Native KVM VMM, connect them through a virtual Ethernet fabric, and verify guest-to-guest ICMP, TCP, UDP and file transfer. This is a native-VMM project: QEMU is not the guest execution engine for acceptance tests.

## Verified starting point

The native VMM currently implements a bounded C control service, a pointer-free Unix-socket ABI, VM/RAM/memory-slot/vCPU lifecycle, and a fixed built-in architecture-specific KVM sentinel payload. Its x86-64 sentinel reports PIO value 42 then HLT; its AArch64 sentinel reports a validated MMIO write.

**It does not yet boot a Linux kernel, load an initramfs or disk image, model a NIC, or provide guest networking.** The existing sentinel is not an operating system boot. Keep QEMU as a separate reference/debugging comparator, not as evidence for native guest boot.

Earlier GitHub Actions experiments booted a temporary Debian 12 guest using hardware KVM and SSH, but that runner was ephemeral. No persistent remote KVM host hostname, SSH route, or registered self-hosted KVM runner is currently recorded. Do not describe that temporary runner as a persistent server.

## Host preflight

Build the existing VMM, then run:

```bash
cd experiments/hypercloud/native_vmm
make clean all
../../scripts/native_kvm_lab/kvm_lab_preflight.sh
```

The preflight is read-only. It reports CPU architecture, `/dev/kvm` permissions, the VMM KVM probe, basic network tooling and current interfaces. It does not load modules, change firewall rules, create bridges/TAP devices, or alter host networking.

A usable host must expose a readable and writable `/dev/kvm` to the VMM service identity. Initial native guest qualification is x86-64; AArch64 follows with its separate Linux boot protocol and device-tree path.

## Existing network baseline

A previous four-guest KVM qualification is already available in GitHub Actions
run `53279019623`. It booted four Ubuntu guests on the same ephemeral x86-64
host, each with 1 vCPU and 1 GiB RAM, and connected them on a private
`10.203.0.0/24` LAN using QEMU TAP interfaces attached to a Linux bridge.
The controller at `10.203.0.10` exchanged 1 MiB tasks with workers
`.11`, `.12`, and `.13`; all three workers returned callbacks, and the
workflow reported `MATRIXFLOW_FOUR_GUEST_CLUSTER_PASS`.

This is a valuable end-to-end networking baseline, but it is **QEMU guest
execution**, not native MatrixFlow VMM guest execution. The GitHub Actions host
and all four guests were ephemeral; this is not a persistent remote server.

## TAP-backed virtual switch daemon

The Linux host-side Ethernet forwarding process is now implemented as
`mf_vswitchd`. It attaches to 2–16 pre-created TAP interfaces using
`/dev/net/tun`, polls them without a helper thread, applies the MAC-learning
switch core, and forwards Ethernet frames to the selected ports. It handles
SIGINT/SIGTERM and closes all TAP descriptors on shutdown.

Build it with `make all`; the binary is `build/mf-vswitchd`. Example,
after creating isolated TAP devices and bringing them up:

```bash
sudo ip tuntap add dev mf-tap-a mode tap
sudo ip tuntap add dev mf-tap-b mode tap
sudo ip link set mf-tap-a up
sudo ip link set mf-tap-b up
sudo ./build/mf-vswitchd mf-tap-a mf-tap-b
```

The daemon does not create interfaces, assign IP addresses, add routes, or
change firewall rules. The caller must provision TAP interfaces and host
network policy explicitly. Do not attach these TAPs to a production bridge or
external uplink during initial guest isolation tests.

This completes a reusable host-side TAP switching component. It does not yet
connect a native guest NIC: the VMM still needs an emulated virtio-net device,
queue handling, and interrupt delivery before Linux guests can use these TAP
ports.

## Native virtual-switch core

A small, bounded Ethernet forwarding core has now been added in
`mf_vswitch.c` / `mf_vswitch.h`. It provides a 16-port bitmap, a fixed
256-entry MAC learning table, 5-minute entry expiry, unicast forwarding,
unknown-unicast flooding, broadcast/multicast flooding, and no ingress-port
reflection. The unit test covers learning, forwarding, flooding, expiry, and
invalid frames. It is currently a tested-core target only: a TAP frontend and
guest virtio-net device/interrupt integration are still outstanding.

Run the switch test with:

```bash
cd experiments/hypercloud/native_vmm
make vswitch-test
```

## Latest build qualification

GitHub Actions run `53284971852` completed successfully on both Ubuntu
24.04 x86-64 and ARM64 build runners. The run compiled the TAP daemon with
`-Wall -Wextra -Werror -pedantic`, passed the virtual-switch unit test,
passed the initramfs builder tests, and generated a valid 2,127,852-byte
SVR4 newc archive with SHA-256
`b9d5f712dfa1c0209ca6a40687e453d52299c1657763b488e0c71963f6821726`.
The existing VMM, control-service, and worker integration tests also passed
on both architectures.

The hardware KVM qualification jobs requiring self-hosted runners were
skipped, and the hosted build runners did not expose an accessible
`/dev/kvm`. Thus this run proves compilation and deterministic tests, not
native Linux boot on hardware. The earlier four-guest QEMU LAN remains the
only completed multi-Linux-guest network demonstration.

## Implemented preparation work

The branch now contains a deterministic `newc` initramfs builder under
`experiments/hypercloud/native_vmm/guest_initramfs/`. It packages a supplied
static BusyBox binary, a minimal `/init`, required applet symlinks, and the
standard initramfs directories. The init script prints a unique
`INITRAMFS_BOOT_OK` marker, reads `mf.role=a|b` from the kernel command line,
and configures the first Ethernet interface with the corresponding isolated
lab address.

Build and unit-test it on an Ubuntu host with the static BusyBox package:

```bash
sudo apt-get install -y busybox-static
cd experiments/hypercloud/native_vmm
make guest-initramfs-test
make guest-initramfs BUSYBOX=/bin/busybox
```

The CI workflow now runs the builder's unit tests and creates the initramfs
artifact on both x86-64 and ARM64 hosted runners. This validates archive
construction only. It does **not** mean the native VMM has loaded a kernel,
executed `/init`, or provided a NIC. The guest initramfs remains a preparation
artifact until native kernel boot and device emulation are implemented.

## Architecture and implementation order

1. **Host qualification:** trusted remote Linux host, accessible `/dev/kvm`, KVM API version, architecture and CPU capabilities. Save preflight output and kernel/host metadata.
2. **Native Linux boot substrate:** add bounded guest-image loading by opaque backing token and offset; validated initial register state; x86-64 Linux boot protocol loader; serial console; timeout and clean shutdown. Pin kernel and initramfs by digest.
3. **First guest:** boot a minimal x86-64 Linux kernel plus initramfs through the native VMM. Require a unique initramfs userspace marker and clean VMM teardown.
4. **Virtual NIC:** implement a deliberately small, testable device model. Start with a bounded virtio-net implementation or a simpler explicit emulated NIC interface; define packet queues and interrupt delivery before connecting it to the guest.
5. **Virtual switch:** add a host-side userspace L2 switch with per-VM ports, MAC learning, broadcast handling, MTU and bounded queues. Keep it separate from the VMM core.
6. **Two-guest network:** boot two independent native guests, assign static addresses on an isolated subnet, then verify ARP/neighbor discovery, ICMP, TCP, UDP and bidirectional SHA-256-checked file transfer.
7. **Lifecycle and isolation:** prove VM stop/restart, queue cleanup, guest failure handling, resource quotas and no cross-VM memory or socket access.
8. **Scale and architectures:** add a third guest, then AArch64 Linux boot and networking. Do not claim multi-vCPU or production isolation until separately qualified.

## Initial guest topology

- Guest A: minimal Debian/BusyBox-derived initramfs, `10.77.0.11/24`
- Guest B: same pinned guest image, `10.77.0.12/24`
- Virtual switch: isolated L2 segment, no external uplink by default
- First acceptance: both guests independently report their identity and IP; bidirectional ping; TCP echo; UDP datagram; 1 MiB file transfer with matching SHA-256.

No guest is bridged to a public or production network during initial qualification.

## Safety and status rules

- Keep `main` untouched; no merge or PR without explicit approval.
- Do not change remote host networking or install/enable system services without an explicit deployment step.
- Do not accept arbitrary host paths or raw guest images through the existing control ABI. Use pinned image digests and bounded image data.
- Keep the VMM service local-only until guest execution and isolation have been reviewed.
- Report software mocks, KVM hardware execution, Linux boot and guest networking as four separate evidence levels.
