# MatrixFlow KVM 64-vCPU / 100-GiB NUMA Qualification

**Branch:** `matrixflow-kvm-numa-64c-100g-lab-v1`  
**Date:** 2027-01-02  
**Status:** QEMU + hardware KVM configuration and full Debian guest boot PASS.  
**Main branch:** unchanged.

## Executive result

MatrixFlow's existing QEMU-backed Linux KVM guest path successfully booted Debian 12 x86-64 with:

- 64 online guest vCPUs.
- 100 GiB configured guest RAM, file-backed by four sparse 25-GiB files.
- Four virtual NUMA nodes.
- 16 vCPUs assigned to each NUMA node.
- Guest-reported usable memory: 103,087,388 KiB (about 98.3 GiB after firmware/device reservations).
- Hardware acceleration: QEMU `-accel kvm`, CPU model `host`.

The guest reported 64 online processors and four NUMA nodes with the expected CPU ranges:

| NUMA node | Guest CPUs | Configured memory |
|---|---|---:|
| 0 | 0–15 | 25 GiB |
| 1 | 16–31 | 25 GiB |
| 2 | 32–47 | 25 GiB |
| 3 | 48–63 | 25 GiB |
| **Total** | **64** | **100 GiB** |

## Qualification runs

### QEMU topology and architecture probe

Run [53276582021](https://github.com/pirateal/MatrixFlow/actions/runs/53276582021) — PASS.

Verified using QMP:

- Hardware KVM created a 64-vCPU x86-64 VM with 1 GiB RAM.
- Hardware KVM created a 64-vCPU x86-64 VM with 100 GiB of sparse file-backed guest memory.
- Four NUMA nodes were created and inspected through the QEMU monitor.
- QMP confirmed 64 vCPUs and 100 GiB base guest memory.
- QEMU AArch64 system machine model started under TCG with 4 vCPUs and 512 MiB.
- QEMU RISC-V 64-bit system machine model started under TCG with 4 vCPUs and 512 MiB.

The ARM64 and RISC-V results are machine-model smoke tests only; they do not claim a complete OS boot in this qualification.

### Full Debian guest boot

Run [53276648037](https://github.com/pirateal/MatrixFlow/actions/runs/53276648037) — PASS.

The test booted a complete Debian 12 cloud guest using hardware KVM, virtio disk and networking, cloud-init and SSH. The guest successfully ran a CPU smoke workload and reported:

- `guest_online_cpus=64`
- `guest_memtotal_kib=103087388`
- `NUMA node(s): 4`
- Node 0 CPUs: 0–15
- Node 1 CPUs: 16–31
- Node 2 CPUs: 32–47
- Node 3 CPUs: 48–63

The host runner had 4 CPUs and approximately 15.6 GiB physical RAM. QEMU emitted the expected warning that 64 guest CPUs exceed the runner's recommended four-CPU allocation.

## Critical interpretation

This proves that QEMU + hardware KVM can expose and boot a complete guest OS with a 64-vCPU, 100-GiB, four-node NUMA virtual hardware configuration. It does **not** prove that the host supplied 64 physical cores or 100 GiB of resident physical RAM.

The four 25-GiB guest memory regions were sparse file-backed mappings. Only pages actually touched by the guest need to become resident/allocated. This is a virtual address-space and backing-store technique, not creation of additional physical RAM. The test host still had only 4 physical vCPUs and about 15.6 GiB RAM, so guest CPU execution was oversubscribed and time-shared.

A production 64-core / 100-GiB machine needs a KVM host with sufficient real CPU and memory capacity. QEMU does not distribute one VM's vCPU threads across separate physical servers. Multi-host aggregation would require a separate MatrixFlow distributed execution and memory-fabric layer.

## Historical architecture mapping

- **SGI / Cray / NUMA concepts:** The four-node virtual NUMA topology is now boot-qualified inside one x86-64 guest. This reproduces guest-visible NUMA topology and locality metadata, not the original proprietary interconnect or cross-host coherent memory.
- **ScaleMP vSMP concept:** A single-host virtual NUMA image is demonstrated. Combining separate physical servers into one coherent SMP is not demonstrated.
- **IBM Parallel Sysplex / DEC VAXcluster / HP NonStop:** These are cluster and coordination architectures, not CPU models. They require multiple guest/host nodes and their respective software or compatible platform; they are not reproduced by this single-VM test.
- **MOSIX:** Could be explored as a multi-Linux-node process/workload migration experiment; not installed or qualified here.
- **Plan 9:** A candidate QEMU guest OS; not boot-tested in this run.
- **PowerVM / IBM POWER:** Requires compatible POWER platform capabilities and is not qualified by the x86-64 KVM test.
- **InfiniBand / RDMA:** Requires suitable host adapters/fabric for real RDMA; not tested.
- **CXL:** QEMU has CXL device-model support on supported machine types, but MatrixFlow CXL guest configuration is not tested here.

## Native MatrixFlow VMM boundary

This qualification uses QEMU's mature PC machine/device model with hardware KVM acceleration. It does not mean the experimental native C VMM directly boots Debian.

The separate native VMM documentation currently specifies:
- Up to 16 managed vCPUs per VM for its fixed demonstration guest.
- 256 MiB guest RAM per VM.
- 1 GiB guest RAM process-wide.
- Fixed built-in demonstration payloads rather than arbitrary Linux guest images.

Therefore, the 64-vCPU / 100-GiB result belongs to the QEMU + KVM guest backend. The native VMM needs substantial general-guest, vCPU-scaling, memory-slot and device-model development before it can provide the same capability independently.

## Next engineering steps

1. Preserve QEMU + KVM as the qualified full-OS backend.
2. Add configurable vCPU topology and NUMA memory-backend definitions to the MatrixFlow guest launcher.
3. Separate virtual RAM size from physical resident-memory budget and expose sparse/file-backed memory as an explicit policy.
4. Benchmark the guest on a genuinely large KVM host (64+ physical cores and at least 100 GiB RAM) before making throughput claims.
5. Explore a multi-host MatrixFlow resource fabric separately; do not describe ordinary QEMU NUMA as cross-server shared memory.
6. Keep native VMM development isolated until its resource limits and arbitrary-guest/device support are expanded and hardware-qualified.
