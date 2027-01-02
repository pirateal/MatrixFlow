# MatrixFlow Four-Guest KVM Cluster

**Branch:** `matrixflow-kvm-four-guest-cluster-v1`  
**Base:** `matrixflow-kvm-hardware-benchmark-v1`  
**Main branch:** untouched; no PR or merge created.  
**Purpose:** prove that four full-system KVM guests can form a private MatrixFlow compute cluster with bidirectional task and result traffic.

## Topology

One Ubuntu 24.04 GitHub-hosted KVM host starts four Ubuntu 24.04 cloud guests concurrently:

| Node | Role | Private address | Guest allocation |
|---|---|---|---|
| node-0 | Controller | `10.203.0.10` | 1 vCPU, 1 GiB |
| node-1 | Worker 1 | `10.203.0.11` | 1 vCPU, 1 GiB |
| node-2 | Worker 2 | `10.203.0.12` | 1 vCPU, 1 GiB |
| node-3 | Worker 3 | `10.203.0.13` | 1 vCPU, 1 GiB |

The four QEMU TAP interfaces attach to a Linux bridge (`br-mf`) on `10.203.0.1/24`. Guest-to-guest traffic remains on this private virtual LAN; this first test does not expose guest services to the public internet and does not use Tailscale.

## Workflow and harness

- Workflow: [`.github/workflows/matrixflow-kvm-four-guest-cluster.yml`](../../.github/workflows/matrixflow-kvm-four-guest-cluster.yml)
- Harness: [`experiments/hypercloud/native_vmm/four_guest_cluster.py`](../../experiments/hypercloud/native_vmm/four_guest_cluster.py)
- Trigger: push to this branch when either file changes, or manual workflow dispatch.
- Guest OS: Ubuntu 24.04 cloud image, full-system QEMU with `-machine q35,accel=kvm -cpu host`.
- Guest networking: QEMU TAP devices attached to a Linux bridge.
- Runtime: Python standard library only; no GPU, CUDA, third-party Python package, or external overlay network.

Node 0 is the controller. Nodes 1–3 run independent TCP workers. The controller sends each worker a deterministic 1 MiB payload and a checksum workload concurrently. Each worker returns its result over the task connection and independently opens a second TCP connection back to the controller with a completion receipt. The controller validates the input SHA-256, repeated-work digest, byte sum, worker identity, and equality of the callback receipt with the task response.

## Acceptance gates

1. All four guests boot and complete cloud-init.
2. Each guest is reachable over the private bridge and reports its guest OS and CPU/memory inventory.
3. All three worker services start and accept controller connections.
4. Three concurrent controller-to-worker tasks complete.
5. All three workers initiate worker-to-controller callbacks.
6. Controller verifies every checksum and callback receipt.
7. Workflow uploads a machine-readable cluster report and serial logs.

## Resource and performance caveats

The hosted runner has a finite physical CPU and memory budget. Four guest vCPUs are virtual allocations, not four guaranteed dedicated physical cores. CPU scheduling and host contention affect results. The initial run is a topology, connectivity, correctness, and fault-isolation smoke test—not a bare-metal performance claim or proof of production readiness.

The first phase deliberately keeps all four guests on one host. It proves guest-to-guest communication and distributed task dispatch inside one KVM host, but does not yet prove cross-host routing, durable task queues, controller failover, or persistent cluster lifetime. Those are subsequent phases.

## Execution record

Initial workflow execution is triggered by the workflow commit. Record the actual GitHub Actions run, per-guest boot status, report checksums, elapsed time, and any failures here after the run completes. Do not mark the cluster qualified solely because the workflow was committed or queued.


## First four-guest networking qualification — passed

Workflow run [53279019623](https://github.com/pirateal/MatrixFlow/actions/runs/53279019623) completed successfully. All four Ubuntu guests booted, all three workers accepted controller tasks, and all three independently connected back to the controller with matching receipts. The smoke test reported `passed: true` and completed its three-worker workload in approximately 0.183 seconds. This validates the single-host KVM private-LAN topology and bidirectional task/receipt flow; it does not yet validate MatrixFlow compute distribution.

## Distributed MatrixFlow FP4 tile qualification — implementation added

The harness now imports the existing `experiments/hardware_pool/worker.py` runtime and `compute_benchmarks.py` workload rather than using a synthetic SHA-only worker. Three workers receive separate row bands of a logical 1024×1024 FP4 matrix:

| Worker | Matrix rows | FP4 cells |
|---|---:|---:|
| worker-1 | 341 | 349,184 |
| worker-2 | 341 | 349,184 |
| worker-3 | 342 | 350,208 |
| **Total** | **1,024** | **1,048,576** |

Each worker runs the existing allowlisted `compute.fp4_vector` modular FP4 addition kernel on its contiguous tile. The controller independently generates expected FP4 values and validates each tile's packed-output SHA-256, sum and carry count. It also verifies the worker identity and the separate callback receipt. The controller combines ordered tile metadata into a manifest digest and checks that all tile row counts and cell counts cover the logical matrix exactly.

This is a distributed FP4 matrix-tile experiment, not yet a distributed native-C FP4 fabric or an FP4 matrix multiplication. The first networking qualification is complete; the new actual FP4 execution run is pending. Record its run ID, per-worker timings, tile digests and final correctness result here only after the workflow completes.
