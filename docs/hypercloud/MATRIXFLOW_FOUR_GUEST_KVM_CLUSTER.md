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


## Distributed FP4 execution — first pass

Workflow run [53279534834](https://github.com/pirateal/MatrixFlow/actions/runs/53279534834) completed successfully on commit `0fe80ca1d9f40c0d96b9973c83d466c74a1f52fe`.

- Four Ubuntu 24.04 KVM guests booted; three worker services announced readiness.
- All 1,048,576 FP4 cells of the logical 1024×1024 matrix were covered exactly once by three row tiles.
- Each worker executed the existing allowlisted `compute.fp4_vector` FP4 modular-add kernel from `experiments/hardware_pool/compute_benchmarks.py`, through `experiments/hardware_pool/worker.py`.
- Independent controller-side reference matched all three worker outputs exactly.
- All three separate worker-to-controller callback receipts arrived and matched their task responses.
- Combined aggregate sum: `7,864,320`; carry count: `491,520`.
- Controller-observed elapsed time for dispatch, compute, reference checks and callbacks: `0.634078 s`.
- Worker kernel timings: worker-1 `0.308684 s`; worker-2 `0.310359 s`; worker-3 `0.143629 s`.
- Per-tile SHA-256:
  - worker-1: `c26dbc53ce9e9e1755db1e4f1d91224c0cfe1f515990cdf25dab9a7b8fc33a07`
  - worker-2: `e075ab196560116bdd94c3ccba3fcdb446af4908556455cccc6ef30a9d7366ac`
  - worker-3: `f5c0bf999a4e0a0f2658f62cd4964c86720c51ec49a66ee8a4053756da71a69e`
- Final harness report: `passed: true`.

This qualifies distributed execution of the existing Python FP4 vector kernel across three KVM worker guests. It is not native C fabric execution and does not establish a performance advantage: the four guests share one hosted physical machine. A follow-up run adds a sequential same-kernel baseline on the controller guest so kernel-only scaling can be compared with the same task partition; the report explicitly labels this as a shared-host virtual comparison.


## Sequential baseline comparison — passed

The follow-up workflow [run 53279950972](https://github.com/pirateal/MatrixFlow/actions/runs/53279950972), commit `6c74d1cae7c201ee4d59dfb2e77a07f221ee207d`, completed successfully.

The same three tile tasks were executed sequentially on the controller guest using the same `WorkerRuntime` FP4 kernel and compared against the three worker results:

- Sequential controller-guest kernel time: `0.269210 s`.
- Slowest of the three concurrent worker kernel times: `0.173768 s`.
- Kernel-only ratio (sequential / slowest worker): `1.549×`.
- Distributed controller-observed elapsed time, including dispatch, networking, checks and callbacks: `0.365463 s`.
- All three sequential tile outputs matched the corresponding distributed worker outputs; independent reference validation passed.
- All worker callbacks were received and matched their task responses; the full report passed.

Interpretation: this run shows a `1.549×` kernel-only advantage for the concurrent worker execution over the single controller guest's sequential kernel execution. It does **not** show end-to-end speedup: total distributed elapsed time (`0.365463 s`) exceeded the sequential kernel-only time (`0.269210 s`). The comparison is within four VMs sharing one hosted machine, not four independent physical servers, and the measurements are preliminary.

Next qualification should target native C FP4 fabric execution and a repeated, warmed-up benchmark with identical input, output validation, and end-to-end serial/distributed timing.


## Native C FP4 LUT2-ALU worker smoke test — passed

Workflow [run 53281006234](https://github.com/pirateal/MatrixFlow/actions/runs/53281006234) completed successfully on commit `fe55892da1030b728d0d7eabaa03e872b4122d9f`.

- The existing `experiments/cache_circuits/fp4_logic_fabric.c` source was included in this isolated branch.
- A native x86-64 C executable was compiled on the KVM host and copied to each worker guest; each worker executed it inside its own Ubuntu 24.04 KVM guest.
- Three workers processed 1,048,576 total FP4 cells (349,184 / 349,184 / 350,208).
- Each worker ran the C `gatealu` path, which evaluates the composed four-bit ALU using LUT2 logic descriptors.
- The controller independently reproduced each tile's result summary; all three worker summaries matched.
- All three workers completed successfully; the workflow marker `MATRIXFLOW_NATIVE_C_FP4_FABRIC_PASS` was emitted.
- This first C pass used the scalar gate-ALU function per element. It did **not** yet exercise the 64-lane bit-sliced kernel or run the full built-in LUT2/ALU/MF4-0 self-tests through the worker wrapper.

The next iteration upgrades the worker executable to call the source's `matrixflow_fp4_compute_shard` bit-sliced path, run `check_gates()` and `check_cpu()` on every worker, and validate all output bytes against an independent scalar reference using global matrix offsets. That stronger qualification is tracked separately; do not conflate it with this scalar C smoke pass.


## Distributed native C bit-sliced FP4 fabric — passed

Workflow [run 53281170416](https://github.com/pirateal/MatrixFlow/actions/runs/53281170416) completed successfully on commit \`82fcbc1db4c3aed2a0a0bf2da5cec9ceeef10eb6\`.

This is the stronger native-C qualification. The worker executable calls the existing \`matrixflow_fp4_compute_shard()\` implementation in \`experiments/cache_circuits/fp4_logic_fabric.c\`, using mode 1 (the 64-lane bit-sliced four-bit ALU), not the earlier scalar \`gatealu\` smoke path.

- All three worker guests executed the native x86-64 binary inside Ubuntu 24.04 KVM guests.
- Every worker independently passed \`check_gates()\`: all 16 LUT2 truth-table descriptors and all 1,024 four-bit ALU input/operation combinations.
- Every worker passed \`check_cpu()\`: the MF4-0 processor-model program produced the expected register and control-flow state.
- Each worker executed three repetitions of its bit-sliced tile kernel.
- The controller independently generated the expected inputs with the same documented index-based sample function and computed scalar ALU outputs; every output summary matched exactly.
- The logical 1024×1024 matrix was partitioned by global index with no gaps or overlaps:
  - worker-1: start 0, 349,184 cells, kernel 0.003059126 s, FNV-1a-64 \`2ad86ca309cd1b6e\`.
  - worker-2: start 349,184, 349,184 cells, kernel 0.003063212 s, FNV-1a-64 \`f3d709607d619275\`.
  - worker-3: start 698,368, 350,208 cells, kernel 0.003086767 s, FNV-1a-64 \`3c0372f54b12ac79\`.
- Total coverage: **1,048,576 FP4 cells**.
- Each worker reported \`fabric_checks=true\`, \`cpu_model_checks=true\`, and \`reference_match=true\`; the controller independently confirmed every field and checksum.
- Final report: \`passed: true\`; workflow emitted \`MATRIXFLOW_NATIVE_C_FP4_FABRIC_PASS workers=3 total_cells=1048576\`.

The executable is compiled on the Ubuntu KVM host and copied to the guests; execution and all correctness checks happen inside each guest. This verifies native CPU execution of the MatrixFlow C fabric across three networked KVM worker guests. It is still a single-host virtual cluster, not three independent physical servers, and these kernel timings are not an end-to-end distributed speedup claim. The native report is present in the workflow job log; the workflow artifact also retains the cluster report and guest serial logs.
