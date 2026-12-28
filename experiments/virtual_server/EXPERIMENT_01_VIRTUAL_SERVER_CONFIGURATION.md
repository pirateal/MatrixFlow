# MatrixFlow Virtual Server — Experiment 01

Status: configuration proposal; not yet executed.
Branch: `matrixflow-three-architecture-lab`

## Objective

Test whether independent GitHub-hosted Linux runners can be coordinated as one logical server with separate control, compute, storage, backup, and routed-network roles. This is a distributed-systems prototype, not a claim that ephemeral runners are persistent bare-metal servers.

## Topology

| Logical role | Count | Responsibility |
|---|---:|---|
| Hub / control plane | 1 | Node registry, job placement, health checks, route coordination |
| Compute workers | 2 | Split a deterministic CPU workload; return results and checksums |
| Storage primary | 1 | Accept test objects/chunks, maintain manifest and checksums |
| Storage replica / backup | 1 | Replicate objects, verify integrity, serve reads after primary failure |

Total: 5 independent runner VMs (one hub plus four workers). Use Ubuntu 24.04 x86-64 initially. Record actual CPU model, vCPU allocation, RAM, cache, disk and network measurements per runner; never assume identical hardware.

## Network model

- Use the existing MatrixFlow authenticated reverse-link / TUN overlay and hub-routed path.
- Each worker initiates outbound connectivity; do not assume inbound ports or stable public IPs.
- Use fixed virtual node identities and per-run credentials.
- Measure hub relay throughput, round-trip latency, retransmissions, bytes transferred and CPU cost.
- Do not enable unrestricted IP forwarding, arbitrary destination routing, or public proxying.

## Storage model and RAID distinction

The first experiment implements application-level chunk replication across two independent runner filesystems. It is **not block-device RAID**: GitHub runners do not share physical disks, and their local disks are ephemeral. A later purchased-server deployment can evaluate actual RAID1/10, filesystem checksums, snapshots, and independent off-host backup.

Test sequence:
1. Write deterministic test objects to the primary storage worker.
2. Replicate each object and manifest to the backup worker.
3. Verify size and SHA-256 at both nodes.
4. Stop or isolate the primary storage service.
5. Read the same objects from the replica and verify identical hashes.
6. Restore the primary and reconcile manifests.

No data in this experiment is durable after GitHub destroys the runner VMs. Keep only small non-sensitive test fixtures; publish result manifests as workflow artifacts.

## Compute model

- Run one bounded deterministic workload on one worker as baseline.
- Partition the same workload across two compute workers.
- Aggregate partial results at the hub.
- Verify exact equality against the baseline.
- Report compute-only time, end-to-end time, data transferred, scheduling/relay overhead, and per-worker CPU utilization.
- Keep the first run small (for example, 2–3 repetitions and a few seconds of useful compute); increase only if results justify it.

## Failure and redundancy checks

- Worker loss: remove one compute worker and verify the scheduler marks it unavailable and does not accept stale results.
- Storage loss: primary unavailable; replica serves verified data.
- Replica loss: primary remains readable but the system must report degraded redundancy.
- Hub loss: explicitly record as a single point of failure in Experiment 01. Do not claim high availability until a second hub/control-plane failover test succeeds.
- Network partition: mark affected nodes unavailable; never silently treat missing results as successful.

## Pass criteria

1. All five runner roles register with unique identities and measured inventory.
2. Two-worker compute returns the exact baseline result.
3. Primary and replica object hashes match.
4. Primary-loss read succeeds from the replica.
5. Worker loss is detected and incomplete work is not committed.
6. Both compute-only and end-to-end timings are reported.
7. The report clearly separates tested behaviour from simulated behaviour and untested production features.

## What this proves — and does not prove

A pass demonstrates a temporary, multi-host logical server assembled from independent hosted VMs. It does not create a persistent server, shared block device, hardware RAID, stable IP network, RDMA fabric, or production-grade HA. Those require purchased or otherwise persistent hosts and physical/network validation.

## Follow-on purchased-server design

Once the hosted prototype validates the software roles, map the same control/data-plane design onto persistent machines:
- 2 control/router nodes for quorum or active/standby control.
- 2+ compute nodes, scaled independently.
- 2+ storage nodes with replicated data; local RAID protects against disk failure, replication protects against node failure, and off-site backup protects against site-level loss.
- Redundant switches/routers and at least two independent network paths where practical.
- Separate management, storage, and compute traffic; add RDMA/RoCE only after NIC, switch, driver, and end-to-end capability are verified.

Do not purchase hardware based only on runner benchmark scores. First collect per-node inventory and measure the actual network and storage bottlenecks.
