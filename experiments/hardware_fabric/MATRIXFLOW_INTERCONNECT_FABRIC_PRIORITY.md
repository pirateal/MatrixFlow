# MatrixFlow Interconnect Fabric (MFIF)
## Priority engineering programme — 2026-12-27

## Executive decision

Make inter-worker communication and hardware interconnect discovery the highest-priority MatrixFlow infrastructure programme. The objective is a heterogeneous compute fabric that can move MatrixFlow tensor tiles and intermediate state between CPUs, accelerators and machines using the best transport actually available.

RDMA is a priority transport for compatible systems, not a universal replacement for networking. The design must also support shared memory, NUMA-local/remote memory, PCIe transfers, TCP and encrypted relays. A transport is considered usable only after an end-to-end transfer has been measured and independently verified.

## What success looks like

Two independently scheduled machines establish a connection, exchange a registered-memory RDMA write/read, verify exact payload bytes and SHA-256, then report latency and throughput. The same application-level tile API must also run over TCP when RDMA is unavailable. MatrixFlow's scheduler chooses from measured capabilities rather than assuming every device supports every path.

## Layered architecture

1. **Discovery plane** — CPU ISA, sockets, NUMA nodes, cache sharing, PCIe tree, NICs, RDMA devices/ports, GIDs, link layer, FPGA/GPU/CXL devices, driver/runtime versions, topology confidence and virtualization indicators.
2. **Control plane** — authenticated worker registration, capability advertisement, liveness, task leases, topology and policy. Keep this separate from bulk data movement.
3. **Transport abstraction** — local shared memory; NUMA placement; PCIe/device DMA where supported; UCX; native RDMA verbs where required; TCP/QUIC; encrypted relay fallback.
4. **MatrixFlow data plane** — versioned tile envelope, payload checksums, sequence numbers, bounded buffers, backpressure, retry and result acknowledgement.
5. **Scheduler** — choose transport and worker placement using measured bandwidth, latency, NUMA locality, CPU cost, payload size, availability and trust boundaries.

## Transport selection

| Scope | Preferred mechanism | Fallback / notes |
|---|---|---|
| Threads on one host | shared memory / cache-coherent memory | process IPC |
| Same host, different NUMA nodes | shared memory with NUMA-aware placement | copy to destination-local memory |
| PCIe devices | supported DMA / P2P | host-staged copy; topology and IOMMU can block P2P |
| Separate RDMA-capable hosts | UCX over RoCE or InfiniBand; verbs for low-level validation | TCP |
| General IP networks | TCP or QUIC | coordinator relay |
| Firewalled/NAT workers | outbound authenticated sessions and relay | direct path when safely established |

**Important distinction:** UPI, AMD Infinity Fabric/xGMI, NVLink-C2C and PCIe are physical platform links. Software cannot create their hardware bandwidth or coherence properties on unrelated machines. RDMA is remote memory access over a compatible fabric, not a universal coherent shared address space. Ordinary Ethernet/TCP remains necessary for hosts without RDMA.

## Why UCX is the leading integration candidate

OpenUCX already abstracts RoCE, InfiniBand, TCP sockets, shared memory and accelerator memory paths. It exposes stream, tag-matched messaging, remote-memory access and atomics, and can select transports using device capabilities and locality. That makes it a strong candidate for the MatrixFlow transport backend rather than writing a new transport stack.

Candidate integration:
- MFIF API: `send_tile`, `receive_tile`, `put_remote`, `get_remote`, `fence`, `flush`.
- UCX UCP as first high-level backend.
- Native verbs/perftest retained for diagnosis and precise RDMA validation.
- Existing MF4/MFNF tile envelope remains the MatrixFlow wire-level metadata and integrity layer.
- TCP/QUIC worker session remains fallback and control-plane bootstrap.

UCX documentation: https://openucx.readthedocs.io/en/master/ucx_features.html
UCX FAQ/device selection: https://openucx.readthedocs.io/en/master/faq.html
UCX source and releases: https://github.com/openucx/ucx

## Current evidence and limits

The four-sample GitHub Actions capability probe completed successfully in run 52068224131. It installed rdma-core, ibverbs-utils and perftest and ran the local inventory script on four independent hosted runners.

The probe reported:
- One sample exposed a Mellanox ConnectX-family PCI device and mlx5 driver / RDMA device.
- Other samples exposed Microsoft MANA or no RDMA device.
- The Mellanox sample's reported GID count was zero in the initial report.
- No two-host RDMA connection, remote memory operation, or RDMA throughput benchmark has yet been demonstrated.

The runner inventory is guest-visible. It does not prove that the host's physical NIC is passed through, that RoCE is provisioned end-to-end, or that two runners share a routable RDMA fabric. Interface-reported speed is not a measured RDMA data rate.

## Phased engineering plan

### Phase 0 — repeatable capability inventory
- Capture PCI vendor/device, driver, firmware where accessible, RDMA device/port state, link layer, rate, GID count and GID type, associated netdev, route/interface mapping, IOMMU/virtualization hints.
- Capture `rdma link`, `ibv_devices`, `ibv_devinfo -v`, `ucx_info -d`, PCIe topology and CPU/NUMA affinity.
- Redact MAC addresses, IPs, GID values, serial numbers and credentials from shared artifacts.
- Classify each sample: RDMA absent, device visible but unusable, local verbs usable, peer path unknown, or peer RDMA validated.

### Phase 1 — UCX software validation
- Install UCX runtime/development tools on Linux x64 and ARM64 where available.
- Record UCX version and available transports/devices.
- Run a local client/server or loopback smoke test only as a software check; do not label it inter-host RDMA.
- Compile a minimal UCP client/server example and run it over TCP fallback.

### Phase 2 — genuine two-host RDMA
- Find two hosts with compatible, active RDMA ports, valid addressing/GIDs and a network path configured for RoCE or InfiniBand.
- Establish connectivity using UCX or rdma_cm; use native verbs/perftest for baseline.
- Run `ib_write_bw`, `ib_read_bw`, `ib_send_bw`, `ib_write_lat` or equivalent only when both endpoints are authorised and reachable.
- Start with small bounded buffers and short runs. Verify remote bytes and SHA-256.
- Measure one-way/round-trip latency, bandwidth, CPU use, payload sizes and error counters.

### Phase 3 — MatrixFlow transport adapter
- Implement UCX backend behind MFIF interface.
- Transfer existing MFNF versioned tile envelopes.
- Test exact INT4/FP4 payloads and matrix result validation.
- Compare TCP vs UCX-RDMA using identical buffers, payload sizes, CPU affinity and repeat counts.
- Report effective payload throughput, end-to-end tile latency, CPU cycles/byte, copy count and correctness.

### Phase 4 — heterogeneous fabric
- Add ARM, Intel, AMD, FPGA, GPU and CXL discovery.
- Add NUMA/cache-line ping-pong and local/remote memory benchmarks.
- Add PCIe P2P only where the platform topology and IOMMU permit it.
- Add multiple rails and adaptive transport selection only after single-link correctness.

## Acceptance gates

A result is not called "RDMA working" until all are true:
1. Two distinct hosts are identified.
2. Both expose usable RDMA devices and active compatible ports.
3. A peer connection is established over the intended RDMA transport.
4. Remote write/read completes without TCP data-plane fallback.
5. Receiver independently verifies payload bytes and checksum.
6. Benchmark records the selected device/port, transport, payload size, duration, latency and effective throughput.
7. A control run over TCP is measured under comparable conditions.

## Safety and operational boundaries

- Capability discovery and local UCX checks are read-only.
- Do not open public listeners, reverse tunnels, expose a runner, add persistent secrets, or provision paid infrastructure without explicit approval.
- Never treat a runner artifact handoff as live networking.
- Never treat loopback as multi-host networking.
- Never treat a Mellanox PCI function in a VM as proof of physical RDMA access.
- Keep the experimental branch isolated until results are reproducible.

## Immediate next actions

1. Inspect and explain the existing Mellanox sample's zero-GID condition using NVIDIA RoCE triage guidance.
2. Add a UCX capability probe across Linux runners.
3. Identify whether any runner pair has routable RDMA-capable interfaces; if not, document the missing infrastructure instead of simulating success.
4. Seek an authorised two-node RDMA environment for the first real transfer.
5. Integrate only after a true remote-memory operation is proven.

## Verified GitHub-hosted runner RDMA inventory (run 52068224131)

The four downloaded JSON artifacts were inspected rather than relying on the earlier verbal summary:

| Sample | Guest-visible CPU | RDMA device | Port observation | Assessment |
|---|---|---|---|---|
| linux-x64-1 | AMD EPYC 9V45 | Microsoft MANA `mana_0` and `manae_0` | `mana_0` ACTIVE, Ethernet, 2.5 Gb/s reported, 16 GID slots; `manae_0` ACTIVE but zero GIDs | MANA verbs device exposed; not evidence of Mellanox |
| linux-x64-2 | Intel Xeon 6975P-C | None listed | No verbs device | No RDMA exposed in this guest |
| linux-x64-3 | AMD EPYC 9V74 | Mellanox vendor 0x15b3, device 0x101a; `mlx5_core`, `mlx5_0` | ACTIVE, Ethernet, 100 Gb/s reported, zero GID slots | Mellanox function and verbs device visible, but current RoCE GID table is empty |
| linux-x64-4 | AMD EPYC 9V45 | Microsoft MANA `mana_0` and `manae_0` | `mana_0` ACTIVE, Ethernet, 2.5 Gb/s reported, 16 GID slots; `manae_0` ACTIVE but zero GIDs | MANA verbs device exposed; not evidence of Mellanox |

On the Mellanox sample, the reported PCIe maximum is 16.0 GT/s x16, but the guest reported current link speed/width as unknown/zero. Do not claim the physical PCIe link is operating at that maximum. The port reports 100 Gb/s but has no GIDs, so the probe has not established a usable RoCE address on that device. The MANA samples expose RoCE v2 GID entries on `mana_0`; the probe output includes private addressing, which is intentionally not reproduced here.

The four samples are separate hosted VMs. We have not established that their RDMA interfaces share a fabric, that the Mellanox sample can route to either MANA sample, or that any host hardware is passed through directly. The current evidence therefore establishes **guest-visible RDMA capabilities**, not a working inter-host RDMA fabric.

### Immediate Mellanox diagnostic sequence

1. On the mlx5 guest, inspect `/sys/class/infiniband/mlx5_0/ports/1/gids/` and `/sys/class/infiniband/mlx5_0/ports/1/gid_attrs/` alongside `ibv_devinfo -v`.
2. Map the RDMA port to its netdev and inspect that netdev's addresses and routes, without publishing private addresses.
3. Check whether the provider exposes a usable RoCE GID only after interface/IP configuration; do not manually configure provider-managed interfaces on hosted runners.
4. Re-run `ucx_info -d` and check whether UCX enumerates `mlx5_0` as an available device/transport.
5. Only then attempt peer connection, and only on an explicitly authorised network where both endpoints are known to be reachable.

The 100 Gb/s report is an advertised device/port rate, not a measured application throughput result.

## UCX implementation research update

The official UCX FAQ confirms that UCX can enumerate available devices with `ucx_info -d`, select devices automatically using bandwidth, latency and NUMA locality, and explicitly bind an RDMA endpoint with `UCX_NET_DEVICES=mlx5_0:1`. It supports TCP sockets when RDMA is unavailable and supports multiple rails (default selection of up to two; configurable up to four in the documented implementation). For RoCE, `UCX_IB_GID_INDEX` selects the GID index. We should not force a GID index until the selected port exposes a valid GID and the network path is known.

This reinforces the proposed split:
- Let UCX select a usable transport by default for normal operation.
- Pin `UCX_NET_DEVICES` and `UCX_IB_GID_INDEX` only in controlled diagnostic runs.
- Record UCX's selected device/transport in benchmark metadata.
- Explicitly test TCP-only and RDMA-only modes separately so TCP fallback cannot be mistaken for an RDMA result.
- Evaluate multi-rail only after single-rail correctness and repeatability are established.

Sources:
- OpenUCX FAQ: https://openucx.readthedocs.io/en/master/faq.html
- OpenUCX FAQ source: https://github.com/openucx/ucx/blob/master/docs/source/faq.md
- NVIDIA MLNX-EN documentation (RoCE enablement and GID-table behavior): https://docs.nvidia.com/networking/display/mlnxenv230705/roce


## UCX runner transport inventory — 27 December 2026

The UCX workflow completed successfully on both runs:
- Run 52068860363: two Linux x64 samples and one Linux ARM64 sample.
- Run 52068868533: two Linux x64 samples and one Linux ARM64 sample.
All six jobs completed successfully and uploaded probe artifacts. This is inventory evidence only; no peer connection or RDMA transfer was attempted.

The artifacts show an important distinction between a verbs provider being installed and a usable RDMA transport being exposed to UCX:

| Sample | UCX version | UCX network transports | RDMA finding |
|---|---:|---|---|
| Linux x64 sample 1 (run 3) | 1.20.0 | TCP on `enp39s0`, loopback; shared-memory transports | No RDMA device in UCX |
| Linux x64 sample 2 (run 3) | 1.20.0 | TCP on `eth0`, loopback; shared-memory transports | No RDMA device in UCX |
| Linux ARM64 sample 1 (run 3) | 1.16.0 | TCP on `eth0`, loopback; shared-memory transports | `mlx5_0` memory domain appears, but UCX reports **no supported devices found** |
| Linux ARM64 sample 1 (run 4) | 1.16.0 | TCP on `eth0`, loopback; shared-memory transports | Microsoft MANA `mana_0:1` exposes `rc_verbs` and `ud_verbs` |
| Linux x64 sample 1 (run 4) | 1.20.0 | TCP on `enp39s0`, loopback; shared-memory transports | No RDMA device in UCX |
| Linux x64 sample 2 (run 4) | 1.20.0 | TCP on `eth0`, loopback; shared-memory transports | MANA is visible to the verbs inventory, but UCX does not enumerate a MANA transport |

The strongest current candidate is the ARM64 MANA sample from run 52068868533. Its read-only inventory reports an ACTIVE Ethernet RDMA port, a 25 Gb/s reported rate, 16 GID slots with RoCE v2 entries, and UCX enumerates `rc_verbs` and `ud_verbs` on `mana_0:1`. The reported rate is not a benchmark, and the guest-visible MANA device does not prove a direct physical NIC path.

The Mellanox result is more nuanced than the earlier zero-GID observation alone: in the UCX ARM64 sample from run 52068860363, UCX loads an `mlx5_0` memory domain but explicitly reports no supported devices. Thus UCX cannot currently select an mlx5 RDMA network device in that guest, even though the verbs/provider layer detects the device. The Mellanox port also has an empty GID table. This is a clear blocker for using that sample as an RDMA endpoint without provider-side changes, which we should not attempt on hosted infrastructure.

### Engineering conclusion

1. **Prioritise MANA/ARM64 as the first UCX-RDMA candidate**, not the Mellanox guest.
2. Find a second authorised host with the same usable MANA RoCE transport and a known routable peer path. A single RDMA-capable runner is insufficient.
3. Before any network test, record the selected device, port, GID type/index, netdev mapping, interface address family, route and UCX transport. Keep private IP/GID details out of public logs.
4. On two approved endpoints, run a bounded UCX client/server transfer with the RDMA transport explicitly constrained, then a separate TCP-only control. Verify the received bytes and SHA-256. Do not accept a successful UCX connection if it silently selected TCP.
5. If no second compatible and reachable host can be found, use the MANA runner only for local provider initialization tests and report that inter-host RDMA remains unproven.

The UCX capability estimates printed by `ucx_info -d` are provider estimates, not measured throughput. The next acceptance gate remains a real remote write/read between two distinct hosts with independently verified data.


## Expanded ARM64 UCX candidate sweep — run 52069241202

The expanded six-job workflow completed successfully: two Linux x64 and four Linux ARM64 inventory jobs. All six jobs uploaded artifacts. This was still read-only discovery; no listener, peer connection, or data transfer was started.

The four ARM64 guest samples split into two provider classes:

| ARM64 sample | Guest-visible RDMA device | Port / GID observation | UCX result |
|---|---|---|---|
| arm64-01 | Microsoft MANA `mana_0:1` | ACTIVE Ethernet; 20 Gb/s reported; 16 GID slots with RoCE v2 | UCX enumerates `rc_verbs` and `ud_verbs`, but cannot open either interface |
| arm64-02 | Microsoft MANA `mana_0:1` | ACTIVE Ethernet; 25 Gb/s reported; 16 GID slots with RoCE v2 | Same: transport enumerated, interface open fails |
| arm64-03 | Mellanox `mlx5_0` | ACTIVE Ethernet; 100 Gb/s reported; zero GIDs | UCX reports no supported network device |
| arm64-04 | Mellanox `mlx5_0` | ACTIVE Ethernet; 100 Gb/s reported; zero GIDs | UCX reports no supported network device |

The two MANA samples are distinct hosted runner VMs and therefore establish that more than one ARM64 guest can expose a MANA RoCE v2 verbs device. However, UCX's device listing contains explicit failures:
- RC: `ibv_create_srq() failed: Operation not supported`
- UD: queue-pair creation fails with `Operation not supported`
- Both interfaces are marked `failed to open interface`.

This is a critical refinement: **MANA is enumerated by UCX, but the UCX verbs transports are not operational in these guest environments.** We must not call these usable UCX-RDMA endpoints, and we must not proceed to an RDMA benchmark just because GIDs exist. The Mellanox samples remain blocked by an empty GID table and UCX's "no supported devices found" result.

### Current decision after the expanded sweep

- There are multiple guest-visible MANA/RoCE candidates, but there are currently **zero verified usable UCX-RDMA endpoints** in this sweep.
- The reported 20/25/100 Gb/s rates are provider-reported port rates, not measured bandwidth.
- No evidence yet establishes that these runners share a routable RoCE fabric.
- Do not try to bypass unsupported queue-pair/SRQ operations or alter hosted-runner provider configuration.

### Next engineering step

Build a small, read-only MANA capability diagnostic that captures provider/device attributes and the exact verbs capability failure, then research Microsoft's documented MANA RDMA support model and Azure VM SKU constraints. In parallel, search for an authorised, controllable two-node environment with a supported ConnectX or other known-good RoCE/InfiniBand adapter. Keep the MFIF transport API unchanged: UCX remains a candidate backend, but the first real RDMA test should use a host pair where both endpoints pass a local verbs initialization check and a peer path is explicitly available. TCP remains the proven fallback.


## Native libibverbs capability results — run 52069580649

The six-job native verbs probe completed successfully and all six diagnostic artifacts were inspected. "Workflow success" means the diagnostic compiled and ran; the device capability results vary by sample.

| Sample | Device | Device query / PD / CQ | RC QP without SRQ | Interpretation |
|---|---|---|---|---|
| x64-01 | Mellanox `mlx5_0` | Pass | Fail | Device opens and reports capabilities, but local RC QP creation fails |
| x64-02 | MANA `mana_0` | Pass | **Pass** | Local RC QP creation works; `manae_0` fails |
| arm64-01 | Mellanox `mlx5_0` | Pass | Fail | Same local RC QP failure |
| arm64-02 | Mellanox `mlx5_0` | Pass | Fail | Same local RC QP failure |
| arm64-03 | MANA `mana_0` | Pass | **Pass** | Local RC QP creation works; `manae_0` fails |
| arm64-04 | MANA `mana_0` | Pass | **Pass** | Local RC QP creation works; `manae_0` fails |

### Important result

Three separate MANA guests (one x64 and two ARM64) successfully opened the device, queried it, allocated a protection domain, created a completion queue, and created a reliable-connected QP **without an SRQ**. The MANA device reports `max_srq=0`, which aligns with UCX's earlier `ibv_create_srq(): Operation not supported` error.

This changes our diagnosis: the MANA provider is not wholly unusable. A minimal native verbs RC QP can be created when the application does not require an SRQ. UCX's current RC transport initialization appears incompatible with this provider capability profile. This is a local object-creation result only; the QP has not been transitioned to RTS, connected to a peer, or used to transfer data.

The Mellanox guests also open and query `mlx5_0`, allocate PDs and CQs, but fail local RC QP creation. The probe does not yet capture provider errno for `ibv_create_qp`, so this failure needs a focused diagnostic before further interpretation.

### Next gated experiment

1. Improve the native probe to capture errno and test supported QP types/capabilities without requesting SRQ.
2. Investigate a minimal MANA RC connection using two authorised, routable endpoints, with small registered buffers and bounded transfer size. This must remain a separate explicitly approved network test; current GitHub runner evidence does not establish peer reachability or a shared RoCE fabric.
3. In parallel, test UCX configuration/version compatibility with MANA's `max_srq=0` capability. Do not label UCX operational until an actual transfer is confirmed to use RDMA rather than TCP.
4. Keep Mellanox as a separate provider investigation because its local RC QP creation currently fails.

No listeners, tunnels, peer connections, or data transfers were started by run 52069580649.



## Expanded native verbs diagnostics — run 52070005482

The follow-up six-job workflow compiled and ran the expanded C probe successfully on all six runners. The probe now records errno, enumerates physical ports, tests RC/UC/UD QP creation, and attempts SRQ creation only when the device advertises SRQ capacity. Artifacts were downloaded and inspected individually.

| Sample | Device visible in this run | Local native verbs result | Interpretation |
|---|---|---|---|
| x64-01 | None | `device_count=0` | No RDMA device exposed in this guest |
| x64-02 | None | `device_count=0` | No RDMA device exposed in this guest |
| arm64-01 | MANA `mana_0` plus `manae_0` | MANA RC QP succeeds; UC and UD fail with errno 95 (`EOPNOTSUPP`); `manae_0` CQ creation fails with errno 19 (`ENODEV`) | MANA RC is the only QP type confirmed locally |
| arm64-02 | MANA `mana_0` plus `manae_0` | Same MANA result: RC succeeds; UC/UD unsupported; `manae_0` CQ fails | Second independent MANA guest |
| arm64-03 | MANA `mana_0` plus `manae_0` | Same MANA result: RC succeeds; UC/UD unsupported; `manae_0` CQ fails | Third independent MANA guest |
| arm64-04 | Mellanox `mlx5_0` | RC, UC and UD QP creation all fail with errno 22 (`EINVAL`); SRQ creation succeeds | Device/PD/CQ are usable locally, but no tested QP type can be created with the current requested attributes |

Additional observations from the same artifacts:
- MANA `mana_0` exposes 16 GID slots and a RoCE v2 GID at index 1. Its active rate in these particular artifacts is reported as 2.5 or 5.0 Gb/s; these are provider-reported link values, not measured RDMA throughput.
- The companion MANA `manae_0` has no GIDs and cannot create a CQ in these guests. Use `mana_0`, not `manae_0`, for further investigation.
- Mellanox `mlx5_0` reports an Ethernet port and a 25 Gb/s active rate in this sample, but its GID table is empty. The exact QP creation error is now errno 22 (`EINVAL`), which narrows the problem to rejected QP creation attributes/provider constraints; it does not prove the NIC is physically unusable.
- The two x64 samples in this run exposed no verbs devices. This demonstrates why runner labels or earlier sample results cannot be treated as a stable hardware guarantee.

### Updated engineering assessment

The strongest repeatable local candidate remains Microsoft MANA `mana_0` on ARM64: three separate guests in this run created RC queue pairs without SRQs. The result is stronger than device enumeration, but still only local queue-pair object creation. The probe has not transitioned QPs through INIT/RTR/RTS, registered remote-access memory, connected distinct hosts, or transferred data.

The next safe technical gate is a bounded local MANA RC self-test: create two QPs, register small buffers, exchange QP metadata locally, attempt the supported state transitions, and test a same-host loopback send or RDMA write if the provider permits it. This will test more of the native verbs path without pretending to be an inter-host result. In parallel, identify a stable, explicitly authorised two-node RoCE environment. A real two-host test must remain separate and must not start public listeners, reverse tunnels, or external services without explicit approval.

No listener, peer connection, remote memory operation, or data transfer was started in run 52070005482.


## Local RDMA self-test results — run 52070735437

The six-runner native-verbs workflow completed successfully after the missing-executable issue was corrected. All six jobs compiled and ran the local self-test and uploaded artifacts. A successful workflow means the diagnostic ran; it does **not** mean the RDMA operation passed.

Observed results from the six artifacts:

| Sample | Device | Self-test result |
|---|---|---|
| x64-01 | Microsoft MANA mana_0 + manae_0 | mana_0: buffer registration and two RC QPs pass; both QPs reach INIT; transition to RTR fails with EPROTO (71). manae_0 has no usable GID. |
| x64-02 | No RDMA device | No local self-test possible (device_count=0). |
| arm64-01 | Mellanox mlx5_0 | No GID is available (EADDRNOTAVAIL, 99); self-test stops before QP creation. Separate capability probe still reports RC/UC/UD QP creation failures with EINVAL (22). |
| arm64-02 | Microsoft MANA mana_0 + manae_0 | mana_0: buffer registration and two RC QPs pass; both reach INIT; first RTR transition fails with EPROTO (71). manae_0 has no usable GID. |
| arm64-03 | Mellanox mlx5_0 | No GID is available (EADDRNOTAVAIL, 99); self-test stops before QP creation. Separate capability probe reports RC/UC/UD QP creation failures with EINVAL (22). |
| arm64-04 | Microsoft MANA mana_0 + manae_0 | mana_0: buffer registration and two RC QPs pass; both reach INIT; first RTR transition fails with EPROTO (71). manae_0 has no usable GID. |

### What this establishes

- The workflow now genuinely compiles and executes the self-test binary.
- Three independent MANA guests progressed beyond device discovery: they registered two 4 KiB memory regions, created two RC QPs and transitioned both to INIT.
- The test did **not** reach RTR, RTS, post a work request, receive a completion, or verify remote memory. Therefore no RDMA WRITE has passed.
- The MANA test selected GID index 0, which ibv_devinfo identifies as a link-local RoCE v2 GID. The same MANA devices expose an IPv4-mapped RoCE v2 GID at index 1. The first RTR failure may be caused by using the link-local GID for this same-host addressing experiment; it is not proof that MANA cannot perform RDMA.
- The Mellanox guests have an empty GID table, so this test cannot address an RC QP on those devices. This is an addressing/configuration blocker in the guest-visible provider state, not a measured network failure.
- The x64 sample without a verbs device is simply ineligible for this test.

### Follow-up correction

Commit 689fa170c1b9a81d7b6477c207a103bbf3868fca changes GID selection to prefer an IPv4-mapped GID (the MANA index-1 form observed in ibv_devinfo) and only fall back to the first nonzero GID. GID values are not printed. The next run will show whether the corrected GID allows the local QPs to reach RTR. Even if it succeeds, a same-host self-target is only a provider diagnostic; it is not a substitute for a connection between two separate hosts.

Workflow run: https://github.com/pirateal/MatrixFlow/actions/runs/52070735437


## Preferred-GID follow-up — run 52070909527

The next six-runner workflow also completed successfully. The executable check passed on all six jobs, and the self-test actually ran. The updated selector correctly preferred MANA's IPv4-mapped RoCE v2 GID at index 1 instead of the link-local GID at index 0. However, the result did not change the QP transition outcome:

- Three MANA guests again passed memory registration, two RC QP creations and both INIT transitions.
- All three failed the first INIT-to-RTR transition with `EPROTO` (71), even when using GID index 1.
- Two Mellanox guests still had no usable GID and stopped at `EADDRNOTAVAIL` (99).
- One x64 guest had no RDMA device.

### Revised diagnosis

The failure is not explained merely by selecting the link-local GID. The current test attempts to connect two QPs on the same guest and points each QP back to the same local GID. That is a self-target topology, not a real peer connection. The MANA provider rejects the RTR transition with `EPROTO`; this may be a provider restriction on this self-target path or an attribute/route mismatch. It does not establish that MANA RC QPs cannot connect to another host.

The local experiment has now reached its useful limit: we have verified PD/CQ creation (from the earlier probe), memory registration, RC QP creation, and INIT state on multiple MANA guests. We have **not** demonstrated RTR/RTS, a work request, a completion, or an RDMA payload transfer. The next meaningful test is a controlled two-host MANA RoCE connection with the peer's actual QPN, PSN, GID and registered-memory address/rkey exchanged between endpoints. We should not continue interpreting same-host self-target failures as an RDMA hardware verdict.

Before attempting that network test, we still need to establish that two selected MANA endpoints have a compatible and reachable RoCE path. No listener, tunnel, peer connection or data transfer was opened by run 52070909527.

Workflow run: https://github.com/pirateal/MatrixFlow/actions/runs/52070909527
