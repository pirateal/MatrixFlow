# MatrixFlow Solaris KVM Laboratory

**Branch:** `matrixflow-kvm-hardware-benchmark-v1`  
**Status:** design and host-side provisioning scaffold; no Oracle Solaris guest installation has yet been claimed.

## Goal

Add an Oracle Solaris 11.4 guest cohort to the existing MatrixFlow KVM lab, then qualify Solaris services and MatrixFlow worker interoperability with the existing Linux, FreeBSD and OpenIndiana guests.

This is a guest-OS experiment inside the existing Linux/KVM host. It does not turn MatrixFlow into a Solaris kernel or claim that Solaris Zones are virtual machines.

## Important compatibility facts

Oracle documents Solaris 11.4 as a KVM guest on Oracle Linux KVM. The documented minimum for VirtIO guest support is Solaris 11.4 SRU 33. Oracle recommends at least two vCPUs and QEMU machine type `pc-i440fx-4.2`. These are the starting settings used by the provisioning script.

- Oracle KVM guest requirements: https://docs.oracle.com/en/operating-systems/oracle-linux/10/kvm-user/kvm-GuestOperatingSystemRequirements.html
- Oracle Solaris 11.4 release notes and installation requirements: https://docs.oracle.com/cd/E37838_01/html/E60973/glmru.html
- Oracle Solaris 11.4 virtualization overview: https://docs.oracle.com/en/operating-systems/solaris/oracle-solaris/11.4/virt-intro/overview-oracle-solaris-11.4-virtualization-environments.html

Oracle Solaris installation media must be obtained by the operator from Oracle Software Delivery Cloud. The script does not download Oracle media, bypass login, or accept license terms.

The Oracle documentation cited is specifically for Oracle Linux KVM. The MatrixFlow host is a Linux KVM environment, but the exact host distribution, QEMU build and device model still need a local qualification run. If `pc-i440fx-4.2` is not advertised by the installed QEMU, stop and inspect available machine types rather than silently changing the guest machine model.

## Initial topology

Start with one guest, then expand to four only after confirming host capacity. Four guests at 2 vCPU and 4 GiB each require at least 8 virtual CPUs and 16 GiB guest RAM, in addition to the KVM host's own memory requirements.

| Guest | Initial responsibility | Solaris capability to investigate |
|---|---|---|
| `mf-solaris114-01` | Control/observability | SMF, DTrace, FMA |
| `mf-solaris114-02` | Data services | ZFS checksums, snapshots, send/receive |
| `mf-solaris114-03` | Worker node A | Zones, resource controls, native C FP4 |
| `mf-solaris114-04` | Worker node B / recovery | SMF restart, DTrace, failover tests |

The script creates a shared libvirt NAT network named `matrixflow-lab` on `10.77.0.0/24`. Guests on that network can address one another directly; NAT provides outbound access. No public inbound ports are opened. Check for subnet overlap before using this network on an existing host. If the network name already exists, the script leaves its configuration untouched.

## Provision one Solaris guest

On the remote Linux KVM host:

1. Obtain an Oracle Solaris 11.4 installation ISO. Prefer media updated to SRU 33 or later.
2. Clone/check out the MatrixFlow branch containing this script.
3. Run:

```bash
sudo env SOLARIS_ISO=/absolute/path/to/solaris-11.4.iso \
  VM_NAME=mf-solaris114-01 \
  bash experiments/hypercloud/native_vmm/create_solaris114_guest.sh
```

Defaults: 2 vCPUs, 4096 MiB RAM, 48 GiB sparse qcow2 disk, VirtIO disk/network, QEMU machine type `pc-i440fx-4.2`. Override with `VM_VCPUS`, `VM_MEMORY_MIB`, `VM_DISK_GIB`, `VM_DIR`, `NETWORK_NAME`, or `MACHINE_TYPE`.

The script refuses to overwrite an existing domain or disk. It creates the libvirt network only if the named network does not already exist.

Use a remote virt-manager connection or an SSH tunnel to the host's loopback VNC listener to complete the interactive installer. Do not expose VNC on a public interface.

## Qualification sequence

### Stage 1 — Guest boot and hardware

Record:
- Solaris release and SRU (`pkg info entire`, `uname -a`)
- QEMU machine type and CPU model
- vCPU and RAM allocation
- VirtIO disk and network device recognition
- guest IP address and DNS reachability

### Stage 2 — Guest-to-guest network

Create the remaining guests on the same `matrixflow-lab` network. Verify:
- each guest receives a unique DHCP address in `10.77.0.0/24`
- bidirectional ICMP where permitted
- TCP connection and transfer in both directions
- reconnect after guest reboot
- isolation from unrelated host networks

Do not treat guest-to-host port forwarding as proof of guest-to-guest communication.

### Stage 3 — Solaris capabilities

1. **ZFS:** create a dedicated test pool on additional virtual disks; verify checksums, snapshots, clone, send/receive and recovery. Never experiment on the root pool or production data.
2. **DTrace:** trace MatrixFlow worker process scheduling, syscalls, memory and I/O; compare the same workload with Linux.
3. **Zones:** create non-global zones and run isolated worker processes; measure resource controls and restart behaviour.
4. **SMF:** package a MatrixFlow worker as an SMF service; test dependency ordering, service restart and fault reporting.
5. **FMA:** capture and document fault-management events that are actually observable in a virtual machine.
6. **IPMP:** attach a second virtual NIC and test path failover. This is a later networking stage, not a prerequisite for basic worker communication.

Kernel Zones and live zone migration are explicitly deferred. They require separate nested-virtualisation and Solaris-version qualification; do not assume they work inside a Solaris guest hosted by Linux KVM.

### Stage 4 — MatrixFlow interoperability

Use the existing MatrixFlow worker protocol rather than inventing a Solaris-only protocol:
- authenticated outbound/reverse worker connection to the controller
- registration, heartbeat, reconnect and task lease
- native C FP4 correctness test
- identical deterministic workload on Linux, FreeBSD, OpenIndiana and Oracle Solaris
- compare throughput, memory, storage and network overhead
- controller/worker loss and task recovery

The current FreeBSD/illumos KVM workflow is a useful starting point, but it runs ephemeral QEMU guests in GitHub Actions. It does not provision the user's remote KVM host and its existing network measurements are not yet guest-to-guest qualification.

## Current boundaries

- No Oracle Solaris ISO is stored in the repository.
- No remote KVM host has been modified by this scaffold.
- No Solaris boot, ZFS, DTrace, Zones, SMF, or cross-guest result is claimed until measured.
- Keep all work on this isolated branch; do not merge to `main` without approval.
