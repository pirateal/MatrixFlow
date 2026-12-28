# MatrixFlow persistent hardware network — deployment plan

**Status:** design prepared; cloud resources not yet provisioned.  
**Purpose:** maintain continuously available MatrixFlow workers, collect repeatable hardware data, and verify real inter-machine communication.

## 1. Design decision

Use GitHub Actions as the control plane and a small persistent cloud worker network as the execution plane.

Do not try to keep standard GitHub-hosted runners alive. GitHub-hosted runner VMs are created for a job and disposed of afterward. GitHub larger runners provide more resources and autoscaling but remain job-oriented; they are not persistent machines.

The first persistent deployment should use two Linux VMs in one datacenter region, attached to the same private VPC:

- mhrf-coordinator-01: coordinator, registry, metrics receiver, test scheduler and one compute worker.
- mhrf-worker-02: independent compute worker and network peer.

The first node can coordinate and compute. A third node is not justified until the first two demonstrate useful scaling.

## 2. Candidate provider and estimated starting cost

DigitalOcean is a candidate because its Droplets support persistent VMs and its VPC provides private connectivity between resources in the same region.

Current published Basic Droplet examples:

| Size | vCPU | RAM | Published monthly price |
|---|---:|---:|---:|
| Basic 1 vCPU | 1 shared | 1 GiB | US$6 |
| Basic 2 vCPU | 2 shared | 4 GiB | US$24 |
| Basic 4 vCPU | 4 shared | 8 GiB | US$48 |

Recommended first two-node proof of concept: two 2-vCPU / 4-GiB Basic Droplets, approximately **US$48/month total**, before tax or optional services. These are shared-vCPU instances, not dedicated compute and not suitable for claims about bare-metal CPU performance. Pricing can change; verify in the provider console before creation.

Use Sydney region if available for both nodes and the account. Keep both in one region and one VPC. Same-VPC private traffic is not billed as public bandwidth by the provider. Cross-region peering is not required for the first experiment.

This is a proposal only. No cloud resources have been created and no spending has been authorized.

## 3. GitHub Actions runner strategy

Keep standard GitHub-hosted runners for:
- clean x86-64 and ARM64 portability checks;
- compiler and OS matrix coverage;
- independent reproducibility checks;
- short-lived build/test jobs.

Do not use GitHub larger runners as a permanent worker pool. They are billed per minute and still execute workflow jobs in managed VMs. Current documentation limits larger runners to organizations on GitHub Team or GitHub Enterprise Cloud.

Do not attach a persistent self-hosted runner directly to this public repository as an unrestricted general-purpose executor. GitHub explicitly warns that untrusted pull-request code can compromise persistent self-hosted runners.

Instead, deploy an MHRF worker agent as a separate service. GitHub Actions can submit signed, allowlisted test requests to the coordinator over HTTPS. Workers poll for approved jobs, retrieve versioned test bundles, execute inside a restricted account/container, and upload structured results. The coordinator never evaluates arbitrary workflow-provided shell commands.

If a GitHub self-hosted runner is later needed, use a private repository or a tightly restricted runner group with approval for all external contributions, no broad credentials, isolated ephemeral job environments, and no access to the worker VPC unless essential.

## 4. Network architecture

GitHub Actions (ephemeral control plane)
          |
          | HTTPS: signed test request / result retrieval
          v
MHRF Coordinator (persistent VM, private VPC)
          |
          +------ private TCP ------ MHRF Worker 02
          |
          +------ local worker

Requirements:
- VPC private addresses for worker-to-worker traffic.
- No public inbound worker ports.
- Coordinator API exposed only through HTTPS with authentication; restrict source access where practical.
- Workers initiate outbound control connections; do not require public inbound ports.
- Separate control and data channels.
- Versioned packet framing with magic, protocol version, source node, destination node, sequence number, payload length, checksum and authenticated transport.
- TCP first for reliable baseline; measure UDP separately; QUIC later for multiplexing and path migration.
- WireGuard may be used for secure overlay connectivity where VPC connectivity is not available.
- RDMA/RoCE is not assumed. It is only recorded as available after device exposure and an end-to-end transfer test.

## 5. First deployment and acceptance tests

### Phase A — inventory and heartbeat
- Provision two persistent Linux nodes in one VPC.
- Install the worker agent as a system service.
- Register stable node IDs, OS, architecture, CPU model/features, core allocation, RAM, cache topology, storage, kernel, compiler and network interfaces.
- Emit heartbeat every 15 seconds; mark a node stale after 60 seconds.
- Record uptime and reconnect behaviour.

### Phase B — actual node-to-node communication
Run from node 1 to node 2 and back:
1. TCP connect and authenticated handshake.
2. 64-byte, 1-KiB, 4-KiB, 64-KiB, 1-MiB and 16-MiB binary transfers.
3. SHA-256 validation at sender and receiver.
4. Round-trip latency, one-way timing where clock sync permits, throughput, retransmits and disconnect recovery.
5. Simultaneous bidirectional traffic.
6. Four-stream and eight-stream tests.
7. Worker restart during a transfer and automatic reconnect.

A packet transfer is considered verified only if the receiver confirms the exact payload length and matching cryptographic hash. A successful local serialization test is not network communication.

### Phase C — distributed computation
- Split a deterministic FP4 vector workload between the two workers.
- Send compact input blocks, compute independently, return partial outputs.
- Compare merged output byte-for-byte with a single-node scalar reference.
- Measure useful work, transfer bytes, serialization cost, scheduling overhead, idle time and total wall-clock time.
- Increase payload size only after small tests pass.

### Phase D — ongoing data collection
- Heartbeat and resource inventory every 60 seconds.
- Short benchmark suite every 6 hours.
- Full CPU/cache/network profile once daily.
- Store raw JSON, logs, node fingerprint, software revision, UTC timestamps and test configuration.
- Never combine results from different hardware fingerprints into one unlabeled average.

## 6. Measurements and acceptance criteria

| Area | Required measurement | Initial acceptance |
|---|---|---|
| Availability | Heartbeats and uptime | Both nodes visible and stable for 24 hours |
| Identity | CPU/OS/RAM/cache fingerprint | Required fields recorded; unknowns explicit |
| Connectivity | Authenticated TCP peer session | Bidirectional session established |
| Integrity | SHA-256 after transfer | Every payload matches |
| Throughput | 1 MiB and 16 MiB transfers | Repeated median and variance recorded |
| Recovery | Worker process restart | Reconnect without manual intervention |
| Distributed compute | FP4 vector partition | Exact match to scalar reference |
| Scaling | One worker vs two workers | Report overhead and speedup; no assumed speedup |

## 7. Security and operations

- Keep cloud API tokens out of the repository and workflow logs.
- Use short-lived credentials and rotate worker certificates.
- Run agents as non-root service accounts.
- Restrict egress and private network ports to the required protocols.
- Pin test bundles to signed commit/release identifiers.
- Do not execute arbitrary code submitted by public pull requests on persistent workers.
- Patch the operating system and agent; record software versions.
- Include a kill switch and a provider-side shutdown path.
- Monitor spending and configure a billing alert before provisioning.

## 8. What is not yet verified

- No DigitalOcean account connection has been established through ChatGPT.
- No Droplets, VPCs, firewall rules, or billing settings have been created.
- No persistent node has been registered.
- No live inter-node communication has yet been demonstrated by this deployment.
- The previously passing GitHub Actions cross-architecture packet test validates software-level packet handling, not a real runner-to-runner network path.
- No RDMA-capable hardware has been acquired or verified.

## 9. Next action

Connect the DigitalOcean integration, then confirm the maximum monthly spend before creating two small Sydney-region VMs. After that, deploy the coordinator and worker agent, run the integrity-checked network test, and only then scale the worker pool.
