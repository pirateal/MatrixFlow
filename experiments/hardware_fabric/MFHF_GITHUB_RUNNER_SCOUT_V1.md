# MatrixFlow Hardware Fabric — GitHub Runner Scout v1

## Purpose

Sample multiple GitHub-hosted runner VMs concurrently and record the CPU and memory topology visible to each guest operating system. The immediate question is whether the available runner pool exposes multi-socket or multi-NUMA machines that MatrixFlow could schedule as high-density local compute nodes.

## Probe coverage

- Linux x64: eight concurrent samples.
- Linux ARM64: two samples.
- Windows x64: two samples.
- CPU model, visible sockets, physical cores, logical CPUs, CPU affinity, L3 sharing groups, NUMA nodes/distances, total memory and selected SIMD capabilities.
- Windows CIM fallback for processor/socket/core/NUMA information.
- Aggregated inventory grouped by visible CPU profile.

## Important interpretation

GitHub-hosted runners are virtual machines (with the single-CPU ubuntu-slim exception, which is a container). The probe records **guest-visible topology**, not the physical host's complete motherboard topology. A VM showing one socket and one NUMA node may be backed by a multi-socket physical server whose topology is hidden by the hypervisor. We must not label it a physical single-socket host.

GitHub documents larger runner VM sizes up to 96 vCPUs in its general-purpose table, but availability depends on account plan and configured runner labels. A 96-vCPU VM is not proof of a 96-socket or multi-socket guest.

## How this helps MatrixFlow

1. Build a measured inventory of CPU models, SIMD support, guest-visible sockets and NUMA domains.
2. Group repeat samples by CPU model and topology, then run MatrixFlow's CPU tile benchmark on the strongest candidates.
3. Where the guest exposes multiple NUMA nodes, test local versus remote memory placement and CPU affinity.
4. If the guest exposes only one NUMA node, use it for high-core-count compute, but do not claim access to physical UPI/Infinity Fabric links.
5. To prove and exploit a physical multi-socket machine, use a runner or bare-metal host that exposes NUMA topology and permits affinity/NUMA measurements.

## Safety and cost

This workflow only runs short read-only inventory probes and uploads small JSON artifacts. It does not open network listeners, create tunnels, request secrets, install persistent agents, or deploy infrastructure. No larger-runner label is assumed or invoked.

## Next milestone

After examining the collected profiles, select any guest-visible multi-socket/multi-NUMA candidates for a NUMA locality benchmark. If none are visible, determine whether a configured larger-runner SKU or a self-hosted bare-metal multi-socket host is needed to expose the underlying topology.

## Interconnect inventory extension

The Linux probe also records the interconnect/device side of each runner:

- PCIe endpoints, class codes, vendor/device IDs, bound driver, negotiated and maximum link speed/width, and IOMMU-group presence.
- Network interfaces, link state, MTU and reported link speed, without MAC or IP addresses.
- InfiniBand/RDMA device presence and port names.
- GPU/display and accelerator-class PCIe devices where exposed.
- Thunderbolt/USB4 device presence.
- Motherboard vendor/model where DMI exposes it.

### Interpretation limits

PCIe endpoint properties do not reveal the entire physical switch tree. Device presence does not prove peer-to-peer DMA is enabled. IOMMU grouping, ACS and root-complex topology can constrain P2P routing. The probe does not issue DMA or change platform settings.

RDMA device presence is stronger evidence of a high-performance fabric than a fast Ethernet NIC alone, but usable RDMA still depends on drivers, provider libraries, permissions, network configuration and a reachable peer. This inventory phase generates no RDMA traffic.

FPGA discovery is best-effort. Boards may present vendor-specific PCIe functions, so a generic scan cannot reliably identify every FPGA. A later targeted pass should recognise common vendor IDs/drivers and query vendor utilities only when installed. It should also inspect FPGA device nodes and loaded runtime modules.

### Interconnects to classify

1. CPU socket fabric: Intel UPI, AMD Infinity Fabric/xGMI, ARM coherent mesh links, inferred through exposed socket and NUMA topology.
2. On-board expansion: PCIe generation/width, switch hierarchy, ACS/IOMMU constraints and peer-to-peer DMA capability.
3. Rack-scale fabric: InfiniBand, RoCE/RDMA, Ethernet speeds and MTU.
4. Accelerator fabrics: NVLink/NVSwitch where visible, GPU peer access, FPGA PCIe links and DMA interfaces.
5. Memory fabric: CXL devices, switches and memory regions where the operating system exposes them.

The next phase must measure links rather than infer performance from labels: CPU cache-line latency, local/remote NUMA bandwidth, PCIe DMA bandwidth, GPU/FPGA peer transfers where supported, and RDMA ping-pong/bandwidth only when a safe peer endpoint exists.