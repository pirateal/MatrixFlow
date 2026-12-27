# MatrixFlow Research and Engineering Project Register

**Last consolidated:** 2026-12-28  
**Primary repository:** [pirateal/MatrixFlow](https://github.com/pirateal/MatrixFlow)  
**Active engineering branch:** `matrixflow-cache-hunter-v1`

This register keeps the related projects visible as one engineering programme while preserving their separate goals, evidence and maturity. A project marked *implemented* may still need target-hardware validation; *proposed* means the architecture or idea exists but should not be represented as a working system.

## Programme vision

Build MatrixFlow into a software-defined computational fabric that can describe, instantiate and execute matrix-based logic structures across local CPU cache domains and distributed machines. Use measured hardware resources, explicit data layouts, verified circuit semantics and controlled communication paths. Progress from deterministic CPU prototypes toward FP4/multidimensional neural workloads and, if justified, FPGA/ASIC mapping.

The central dependency chain is:

```text
MatrixFlow logical / circuit representation
             |
             v
Cache-resident circuit populations (ICRB)
             |
             v
Measured cache-local execution engine
             |
             v
Hardware Resource Fabric + transport adapters
             |
             v
Distributed circuit / matrix / FP4 tile execution
             |
             v
MatrixFlow NPU and MoE / LLM acceleration
```

Conway, Ollama, remote desktop/media, Breadboard OS and game development are related validation or separate product tracks. They should not be confused with proof of the core circuit fabric.

## 1. Core MatrixFlow computational architecture

**Status:** long-running research programme; multiple prototypes and historical experiments exist.

The MatrixFlow concept expresses logic and arithmetic through matrix, tensor, FP4, GF(2), Z16 and other structured transformations. The current engineering direction emphasises layered and multidimensional structures, nonlinear combinations and feedback rather than assuming simple symmetric 2D matrices are sufficient.

Key research themes:

- Logic and arithmetic represented through matrix/lattice transformations.
- FP4/FP8 node representations and reversible packing/reconstruction.
- 2D, 3D, 4D and 6D tensor layouts with multiple axes and local interaction cores.
- Circuit templates for ALU, memory, logic, processor, neural and control units.
- Exact reference implementations and explicit tests before introducing approximation.

Useful starting points: [Matrix-chip-list](../Matrix-chip-list), [Matrix-chip-list-2](../Matrix-chip-list-2), [working-vector-chips](../working-vector-chips/README.md), and [MatrixFlow Cache-Resident Virtual Circuit Fabric](MATRIXFLOW_CACHE_CIRCUIT_FABRIC.md).

**Next engineering gate:** establish a compiler/runtime representation that connects a circuit specification to actual packed MatrixFlow structures, with deterministic reconstruction and exact reference tests.

## 2. Cache Hunter and cache-resident computing

**Status:** 20-runner historical acquisition verified; exact-target benchmark cohort [52125607105](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105) has its first exact 6975P-C / 480 MiB L3 hit (candidate 004); its circuit sweeps are still running.

**Objective:** discover high-cache CPU workers, qualify them by measured capabilities, and keep useful MatrixFlow working sets local to each host.

The Cache Hunter project verified a historical cohort of 20 simultaneous GitHub-hosted VM jobs, each reporting an Intel Xeon 6975P-C and 480 MiB of VM-visible L3. The arithmetic total was 9.375 GiB across 20 independent VM-visible cache domains. The cohort was temporary; it did not form a coherent cache, prove exclusive physical cache ownership, or persist after the jobs released their runners.

Key files:

- [Cache Hunter design and results](CACHE_HUNTER_DESIGN.md)
- [20-node fast-cache compute plan](MATRIXFLOW_20_XEON_CACHE_COMPUTE_TEST_PLAN.md)
- [20-runner acquisition result](CACHE_HUNTER_20_XEON_6975PC_RESULTS_2026-12-27.md)
- [Native cache/FP4 benchmark](../experiments/xeon6975pc_bench/cache_fp4_bench.cpp)

**Current execution:** candidate 004 passed the strict CPU/L3 probe with Intel Xeon 6975P-C, 4 visible CPUs and one unified 480 MiB L3 group shared across CPUs 0–3. Its three circuit binaries compiled and all circuit self-tests passed; the full 16–512 MiB circuit sweeps are in progress. Other candidate jobs remain queued, so this is one qualified host, not a newly verified 20-host cohort. The v1 cache/FP4 throughput fields from this run are excluded because compiler review found timed-loop work could be optimised away; corrected schema v2 is under self-test in [run 52126342531](https://github.com/pirateal/MatrixFlow/actions/runs/52126342531). **Next gate:** collect the circuit artifacts, then rerun cache/FP4 with the corrected v2 harness; verify distinct runner identities and identify the measured cache knee. A requested allocation size is not proof of L3 residency.

## 3. Cache-resident virtual circuit fabric (ICRB)

**Status:** isolated ALU, stateful ALU/register pipeline and recurrent two-ALU feedback prototypes implemented; all correctness and quick-profile CI passed; first exact-target 6975P-C host passed all three circuit self-tests and is running full profiles.

**Objective:** instantiate large populations of logical MatrixFlow circuit instances in compact matrix/bit-plane representations, then execute those instances near the CPU cores while their working data remains cache-local.

The first native ICRB prototype stores 64 independent 4-bit ALUs in one aligned 128-byte word. Each bit in a 64-bit plane is one logical circuit lane. It implements ADD with carry, XOR, AND and OR. The exhaustive 1,024-case truth table and 65,536 seeded lanes pass exact comparison with an independent scalar ALU reference. A two-stage ALU-to-ALU cascade also passes exhaustive and seeded tests. A separate stateful ALU → four-register bank → ALU pipeline has been implemented, with independent stage opcodes, per-lane register selectors, write-through semantics and scalar-reference tests for all 16 read/write selector pairs plus 65,536 seeded lanes. A recurrent two-ALU feedback circuit now performs ordered register writes and inter-tick state propagation; CI covers all 256 selector combinations and 65,536 randomized circuits over 32 ticks.

Local quick-profile tests on a 3-vCPU AMD EPYC 9V74 VM with 32 MiB VM-visible L3 passed. The observed bit-sliced/scalar lane-by-lane ratios ranged from approximately 114.6× to 129.3× for 1, 4 and 16 MiB working sets. These are local representation-level results, not target Xeon data, not proof of full L3 residency and not a comparison against an optimised commercial ALU.

Files:

- [Circuit fabric architecture](MATRIXFLOW_CACHE_CIRCUIT_FABRIC.md)
- [ICRB source](../experiments/circuit_replication/matrix_circuit_replication.cpp)
- [ICRB README](../experiments/circuit_replication/README.md)
- [ICRB CI workflow](../.github/workflows/matrixflow-circuit-replication.yml)
- [ALU-register-bank-ALU pipeline source](../experiments/circuit_replication/matrix_pipeline_benchmark.cpp)
- [Recurrent feedback source](../experiments/circuit_replication/matrix_feedback_benchmark.cpp)
- [Per-host report packager](../experiments/circuit_replication/package_host_report.py)
- [Exact-target Xeon cache/circuit benchmark workflow](../.github/workflows/matrixflow-6975pc-cache-bench.yml)
- [Latest exact-target benchmark run](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105)
- [Tracking issue #525](https://github.com/pirateal/MatrixFlow/issues/525)

**Target-host validation now active:** candidate 004 in run [52125607105](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105) reported Intel Xeon 6975P-C, four visible CPUs and 480 MiB VM-visible L3; all three circuit compilers and scalar-equivalence self-tests passed on that host. Its full working-set sweeps are not yet complete and no target-host circuit throughput figures are published yet. Cache/FP4 v1 bandwidth rates from that same run are invalid due to an anti-optimisation flaw; the corrected v2 harness is queued for independent self-test [52126342531](https://github.com/pirateal/MatrixFlow/actions/runs/52126342531).

**Next gate:** collect and aggregate exact-target per-host circuit reports, verify distinct runner IDs and exact CPU/L3 identity, correlate all three circuit curves with a corrected cache/FP4 v2 baseline, then extend the circuit template toward matrix memory, additional feedback stages and richer FP4/MatrixFlow lowering.

Terminology: this is **virtual logical circuit replication in software**. It does not physically replicate transistors or fabricate an integrated circuit. FPGA/ASIC synthesis is a separate later stage.

## 4. MatrixFlow Hardware Resource Fabric (MHRF)

**Status:** documented baseline, probes and partial transport experiments exist; unified registry/scheduler is a development milestone.

**Objective:** turn independent machines into a measurable, schedulable resource fabric. Discover hardware, record evidence and provenance, classify connectivity, allocate work, verify results, measure data movement and recover from unavailable workers.

The registry should distinguish advertised, detected and measured capabilities. CPU model, L1/L2/L3 topology, RAM, storage, SIMD, accelerators, NUMA, network interfaces, routes, RTT and end-to-end transport tests must be recorded separately.

Files:

- [Hardware Resource Fabric design](HARDWARE_RESOURCE_FABRIC.md)
- [Cache fabric probe](../experiments/hardware_resource_fabric/cache_fabric.py)
- [Worker probe](../experiments/hardware_resource_fabric/probe_worker.py)

**Next gate:** publish a reproducible hardware discovery report for the available runner cohort, then implement versioned resource records, tile ownership, cache-aware scheduling and fault-aware worker lifecycle management. Do not infer a working accelerator or transport from an installed package or advertised device name.

## 5. Network and inter-CPU communication fabric

**Status:** several transport prototypes and test records exist; the target is a qualified adapter stack, not one assumed universal transport.

The work includes:

- MFC1 authenticated application messaging through an outbound HTTPS relay.
- MVTCP / TUN and relayed TCP experiments.
- GitHub artifact handoff for delayed coordination and integrity checks.
- Direct TCP reachability probes.
- Future QUIC and RDMA/RoCE adapters where endpoint hardware and network topology genuinely support them.

Relevant records: [MVTCP test log](../experiments/network_controller/MATRIXFLOW_MVTCP_TEST_LOG.md), [directional communication test plan](MATRIXFLOW_DIRECTIONAL_COMMUNICATION_TEST_PLAN.md), and [four-CPU all-to-all test](MATRIXFLOW_FOUR_CPU_ALL_TO_ALL.md).

**Important distinction:** MFC1 relay messaging is not direct peer TCP, QUIC or RDMA. GitHub artifact exchange is not a live data plane. RDMA requires compatible physical devices, fabric configuration and an end-to-end transfer test.

**Next gate:** establish one repeatable four-host live data path, report goodput/latency and message overhead, then compare relay TCP/QUIC and RDMA only on qualified hosts.

## 6. Conway's Game of Life — deterministic distributed compute testbed

**Status:** scalar/packed CPU implementation and local partition/halo tests exist; genuine four-host halo exchange still needs an accepted end-to-end run.

Conway is useful because its rules are deterministic and every distributed tile can be compared against a monolithic reference. It validates cache tiling, persistent CPU workers, halo geometry, generation barriers and network message correctness.

Files:

- [20-CPU plan](MATRIXFLOW_CONWAY_20_CPU_CELLULAR_AUTOMATA_PLAN.md)
- [single-CPU implementation](MATRIXFLOW_CONWAY_SINGLE_CPU_IMPLEMENTATION.md)
- [parallel/partition milestone](MATRIXFLOW_CONWAY_PARALLEL_PARTITION_MILESTONE.md)
- [four-worker live halo design](MATRIXFLOW_CONWAY_FOUR_WORKER_LIVE_HALO.md)
- [worker source](../experiments/conway_life/conway_distributed_worker.py)

The first 4-host live design uses a 2×2 tile grid and the MFC1 relay. A failed relay-discovery attempt and queued jobs did not exercise live halo exchange. Do not claim distributed correctness or speedup until the gateway and all workers pass and their reports are collected.

**Next gate:** reliable rendezvous/startup and an accepted four-host exchange; then compare local compute time, message time, waiting time and total generation time. Only then expand to 8 or 20 workers.

## 7. MatrixFlow NPU, FP4 neural compute and MoE

**Status:** research and experimental implementations; hardware speedup and production model quality are not yet established.

The NPU work explores MatrixFlow as a tensor/circuit controller for neural workloads: FP4/FP8 representations, tensor contraction, multidimensional projections, expert-axis decomposition, nonlinear local interaction cores and feedback. A current research direction is the 4D cross-lattice projection:

`[output_cell, input_cell, local_output, local_input]`

with shared learned bases on outer axes, a small interaction core per cell and an INT4 residual for information not captured by the shared basis.

Existing code includes [real MoE expert-axis analysis](../experiments/moe_expert_v1/analyze_real_moe_expert_axis.py). Related work continues on the [OLMoE expert branch](https://github.com/pirateal/MatrixFlow/tree/mf-npu/olmoe-expert-v1/experiments/moe_expert_v1).

**Next gate:** use a known small MoE checkpoint, preserve exact baseline outputs, measure compression/reconstruction error, memory traffic, cache locality, tokens/s and time-to-first-token. Only claim model acceleration after comparison against the same model and hardware baseline.

## 8. Distributed Ollama and model-serving runtime

**Status:** a web-chat workflow and prior distributed-worker experiments exist; user-reported four-runner/16-thread inference was functional but slow to load.

The project covers model hosting, worker allocation, model sharding/RPC, generation, browser chat and lifecycle management. Keep the single-runner Ollama chat workflow distinct from the multi-runner inference path.

Relevant file: [Ollama rolling web chat workflow](../.github/workflows/matrixflow-ollama-chat.yml). Related multi-peer work includes the Petals four-peer workflow.

**Next gate:** document the exact worker topology and model placement, then measure cold-load time, warm-load time, tokens/s, first-token latency, RAM/VRAM use, network traffic and output correctness. The goal is a repeatable CPU-first path with CUDA acceleration when available.

## 9. Remote Linux desktop and remote media offload

**Status:** XFCE + Xvfb + x11vnc/noVNC + temporary tunnel workflow has been confirmed usable by the user. Media offload is a separate prototype/research track.

The desktop is a control plane for terminals, editors and GUI work. The media research separates browser video playback from remote desktop pixel streaming: first establish conventional H.264/FFmpeg/WebRTC baselines, then evaluate MatrixFlow-native representations or reconstruction as a distinct research experiment.

Files:

- [Remote media offload architecture](REMOTE_MEDIA_OFFLOAD.md)
- [XFCE desktop workflow](../.github/workflows/matrixflow-xfce-desktop.yml)
- [NoMachine / remote desktop experiments](../.github/workflows/matrixflow-nomachine-desktop.yml)

**Next gate:** get reproducible CPU video encode/decode and browser playback measurements; keep the confirmed simple desktop connection path stable. Do not claim MatrixFlow replaces H.264/HEVC without bit-exact or quality-qualified results and performance comparison.

## 10. Breadboard OS

**Status:** architecture concept; separate from the current MatrixFlow cache/circuit branch.

The design target is a 64-bit x86-64 operating system whose prediction modules may suggest likely outcomes while a classical deterministic implementation guarantees correctness: **neural guesses, deterministic guarantees**. The incremental route is Rust/x86-64 assembly, QEMU tests, a minimal boot/kernel path, then carefully isolated prediction modules.

**Next gate:** define a tiny executable milestone (boot, memory map, serial output, deterministic test harness) before integrating MatrixFlow or predictive modules. This is a separate OS project, not a feature of the ICRB benchmark.

## 11. Matrix cryptography and hash-computation experiments

**Status:** exploratory code and documentation exist; production-grade validation and performance claims require renewed independent testing.

The repository contains Matrix Logic SHA-256 notes and scripts in `sha256-matrix/`, including Stratum-related experiments. These are research starting points, not evidence that a MatrixFlow implementation is faster or more secure than established cryptographic implementations.

**Next gate:** validate against official known-answer test vectors, compare every output with a trusted implementation, review integer overflow/rotation semantics, then benchmark equal workloads with compiler and hardware details recorded. For mining or protocol applications, measure complete end-to-end work, not only a kernel microbenchmark.

## 12. Game development — Excitebike starting point

**Status:** creative project noted; detailed game specification and source have not yet been located in the current repository branch.

The user identified Excitebike as the first game they made. Preserve this as a separate game-development thread rather than assuming there is an existing playable build. A future implementation can use an original motocross game concept with track editing, bike physics and side-scrolling presentation, without copying proprietary game assets or code.

**Next gate:** recover the original idea/source or define a small playable prototype. This is independent of the MatrixFlow hardware roadmap.

## Priority order

The following order maximises reuse between projects:

| Priority | Workstream | Immediate deliverable | Why it comes here |
|---:|---|---|---|
| P0 | ICRB circuit fabric | CI pass and full target L3 sweep | Gives a concrete logical-circuit workload |
| P0 | Cache qualification | Per-node cache knee and stable working-set report | Converts nominal L3 capacity into usable measurements |
| P1 | MHRF | Resource registry and scheduler baseline | Makes nodes and their limits discoverable |
| P1 | Transport | Reliable four-host live data path | Enables multi-node circuit and tile ownership |
| P1 | Connected circuits | ALU/register/memory pipelines | Tests circuit composition, state and feedback |
| P2 | MatrixFlow NPU/MoE | Exact FP4/lattice projection and model comparison | Applies the compute fabric to neural workloads |
| P2 | Distributed Ollama | Reproducible model-serving benchmark | Provides an end-to-end inference workload |
| P2 | Conway | Accepted four-host halo result | Continues as a deterministic transport/stencil validation |
| P3 | Remote media | Conventional CPU/browser baseline | Supporting runtime and media research |
| P3 | Breadboard OS | Minimal QEMU boot/test milestone | Separate systems research |
| P3 | Game development | Recover/define the Excitebike-inspired prototype | Separate creative project |

## Engineering rules across all projects

1. Separate implemented, locally tested, CI-tested, target-hardware tested and distributed-validated results.
2. Preserve a conventional scalar/reference implementation for every new circuit or numerical transform.
3. Record CPU topology, cache topology, compiler, memory size, network path and exact test input.
4. Measure compute, memory, communication, synchronisation and startup costs separately.
5. Treat aggregate L3 across hosts as a sum of independent local cache domains, never as one coherent cache.
6. Do not promote theoretical capacity arithmetic or a microbenchmark ratio into a system-level performance claim.
7. Keep research branches and deliverables linked back to this register so a new engineer can recover the project state.

## 2026-12-28 — Cache-resident virtual circuit fabric update

- The corrected Xeon cache/FP4 harness v2 self-test passed: observable checksums and sanity bounds validated, zero FP4 round-trip mismatches, exact tiled GEMM reference outputs at 64/128/256.
- Exact-target cohort [52125607105](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105) has four qualified distinct Xeon 6975P-C / 480 MiB L3 runner IDs (004, 006, 009, 018). Only 006, 009 and 018 remained active at the last check.
- Candidate 004 passed all circuit correctness tests and completed full ALU and ALU/register working-set sweeps. The 480 MiB results were 8.796B and 1.659B bit-sliced evaluations/s respectively, with 87.33× and 140.52× comparisons to the scalar references. Candidate 004's recurrent-feedback sweep and final report were interrupted at the workflow's 35-minute timeout; treat those ALU/pipeline numbers as log-backed partial evidence, not a complete host report.
- Raise the target job timeout before restarting the cohort. Keep the existing 20-runner concurrency ceiling and do not start another cohort while this run is active.
## Final outcome — Xeon circuit cohort cancelled by user (2026-12-28)

- Cohort [52125607105](https://github.com/pirateal/MatrixFlow/actions/runs/52125607105) was cancelled because the full run took too long. All 256 jobs are terminal; zero jobs remain queued or running.
- Eight exact Xeon 6975P-C / 480 MiB L3 candidates qualified: 004, 006, 009, 018, 033, 038, 040 and 043. All eight compiled all three circuit implementations and passed their correctness suites.
- Candidates 004, 006, 009 and 018 completed full ALU and ALU/register pipeline cache-size sweeps with exact output checksums. Their recurrent-feedback performance sweeps were interrupted. Candidates 033, 038, 040 and 043 did not complete full circuit performance sweeps.
- The corrected cache/FP4 harness v2 self-test passed separately; the cohort itself used the older v1 cache/FP4 harness, so its affected bandwidth/throughput fields remain excluded.
- Future MatrixFlow hardware tests should start small: 1–2 workers, quick 1/4/16/32 MiB profiles, early report upload, then staged expansion. The manual workflow now defaults to the quick profile; full sweeps remain opt-in.

## 2026-12-28 — Packed FP4 circuit bridge

- Added `experiments/circuit_replication/matrixflow_fp4_circuit_bridge.cpp` and shared kernel `matrixflow_bitplane_alu.hpp`; the original ICRB now uses the same ALU primitive.
- Validated FP4 packing, odd-length handling, all 256 Z16/GF(2) input pairs and 65,539 random node exact reconstruction locally with GCC `-Werror`.
- The initial bridge path is slower than scalar packed arithmetic (about 31–33M vs 225–233M nodes/s) because it converts to planes and immediately reconstructs. The next experiment should preserve bit-plane state across multiple operations to amortize conversion.
- Circuit CI now runs the bridge self-test and small baseline; manual dispatch defaults to quick mode and full sweeps require explicit selection.
- Detailed design: `docs/MATRIXFLOW_FP4_CIRCUIT_BRIDGE.md`.


## Persistent FP4 plane-chain experiment — 2026-12-28

- Extended the FP4 bridge with row-major 8×8 tile addressing (64 lanes per tile).
- Added the fused sequence `Z16_ADD(A,B) → GF2_XOR(result,C) → Z16_ADD(result,D)`, keeping both intermediate results in bit planes and reconstructing only the final output.
- Added an exhaustive test of all (16^4=65,536) input combinations and a 65,539-node randomized odd-tail case.
- The quick benchmark now preserves the initial conversion-heavy single-op baseline and adds a median-timed persistent-chain comparison with identical packed inputs, exact output checks and alternating implementation order.
- CI run [52136293971](https://github.com/pirateal/MatrixFlow/actions/runs/52136293971) was queued at documentation time; no persistent-chain performance numbers are claimed until its artifact is available.
