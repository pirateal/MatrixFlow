# MatrixFlow GhostMesh — Four-Worker Resource Orchestration Pilot

Date: 2026-12-29  
Branch: matrixflow-three-architecture-lab  
Workflow run: https://github.com/pirateal/MatrixFlow/actions/runs/52321888604  
Workflow definition: .github/workflows/matrixflow-ghostmesh.yml

## Executive result

The first GhostMesh orchestration pilot completed successfully across four independent GitHub-hosted runner allocations: two x86-64 workers and two ARM64 workers. All ten workflow jobs passed, including discovery, coordinator planning, four worker executions, and global receipt verification.

The coordinator discovered each worker's architecture, CPU model, cache profile and usable FP4 backend. It then assigned a bounded 64 KiB slice to each worker and selected an execution layout from that worker's capabilities.

The four workers processed 262,144 input bytes in total. Each worker checked its outputs against a scalar reference. The coordinator independently reran every assigned slice using the flat reference layout, verified all checksums, and confirmed that the assigned ranges were contiguous, non-overlapping and complete.

## Project 2501 analogy, translated into engineering

The fictional Puppet Master is not a literal malware implementation target. The useful architectural analogy is a distributed control plane that can understand heterogeneous hosts and coordinate their resources.

| Fictional concept | GhostMesh experiment |
|---|---|
| Finds networked hosts | Explicit discovery jobs for four enrolled GitHub runners |
| Understands the host | Read-only CPU, cache, architecture and SIMD inventory |
| Redirects host resources to its task | One bounded, predeclared FP4 computation per worker |
| Adapts to different hosts | Capability-based execution-layout selection |
| Coordinates multiple hosts | A controller-generated, deterministic task matrix |
| Maintains a picture of distributed activity | Run-scoped JSONL event ledger and worker receipts |
| Gains resilience through diversity | x86-64 and ARM64 workers execute under different hardware profiles |
| Learns and evolves | Not implemented; measured evidence is retained for later tuning |

The system did not acquire hosts or run without their owners' explicit invocation. It does not claim sentience, self-preservation, or autonomous replication.

## Implementation

New experiment components:

- experiments/ghostmesh/ghostmesh_worker.c — bounded FP4 worker executable.
- experiments/ghostmesh/controller.py — inventory parser, capability planner, task validator and receipt verifier.
- experiments/ghostmesh/README.md — architecture, run procedure and boundaries.
- .github/workflows/matrixflow-ghostmesh.yml — four-worker discovery, plan, execute and verify workflow.

The worker reuses MatrixFlow's existing runtime-dispatched FP4 kernels from experiments/simd and CPU feature detector from experiments/runner_probe. ARM workers compile and link the SVE implementation when available.

### Workload

Each worker processes its own 65,536-byte logical segment using the same three-stage computation:

1. Independent packed FP4 lane addition: A + B -> SUM, CARRY1.
2. Bytewise transform: MIXED = SUM XOR C.
3. Independent packed FP4 lane addition: MIXED + D -> OUT, CARRY2.

Each packed byte contains two independent FP4 lanes. The scalar verification checks every output byte, both lane results, and both carry flags.

### Capability selection

The coordinator used the following provisional policy:

- Select a 16x16 cell layout for an x86-64 worker only when AVX-512 and at least 32 MiB of visible L3 were reported.
- Select the flat reference layout for other profiles.

This policy was based on the preceding MCCE cell sweep (run 52319502587). It is a pilot heuristic, not a universal rule for all processors. The earlier MCCE three-allocation repeatability test (run 52318800092) and cell sweep provide the relevant prior tuning evidence.

### Successful worker receipts

| Worker | CPU model | Architecture | Backend | Layout | Start byte | Count | Median ms | MiB/s | Checksum |
|---|---|---|---|---|---:|---:|---:|---:|---|
| worker-x86-01 | AMD EPYC 9V45 96-Core Processor | x86-64 | AVX-512 | 16x16 cell | 0 | 65,536 | 0.034432 | 1815.17 | 77d7aeb9a1b0d1b0 |
| worker-x86-02 | AMD EPYC 9V74 80-Core Processor | x86-64 | AVX-512 | 16x16 cell | 65,536 | 65,536 | 0.046659 | 1339.51 | 4602b9197cd74331 |
| worker-arm-01 | Neoverse-N2 | ARM64 | SVE | Flat | 131,072 | 65,536 | 0.067796 | 921.88 | b40180d98e68d55e |
| worker-arm-02 | Neoverse-N2 | ARM64 | SVE | Flat | 196,608 | 65,536 | 0.067827 | 921.46 | 2ead0d2b801db8ec |

Worker throughput is per-allocation telemetry, not a controlled cross-architecture benchmark. CPU models, virtual-machine allocations and other conditions differ. These rates should not be interpreted as a direct x86-versus-ARM performance comparison.

The scheduler assigns work based on the individual inventory rather than relying on the operating-system runner label. An earlier development run demonstrated that two x86-64 allocations can receive different layouts when one does not meet the AVX-512/cache threshold.

## Global verification

All four worker jobs completed successfully. The verify job then:

- Loaded all four worker receipts and the coordinator's task plan.
- Checked each receipt against its exact worker ID, task ID, start, count and layout.
- Required the worker-reported architecture and scalar-reference check to match.
- Recomputed every segment with an independent flat reference executable.
- Compared the reference checksum with the worker checksum.
- Verified that the four ranges start at byte zero, have no gaps or overlaps, and cover exactly 262,144 bytes.
- Wrote GHOSTMESH.md and ghost-ledger.jsonl.
- Emitted GHOSTMESH_GLOBAL_VERIFY_PASS.

Combined receipt digest (SHA-256 over the ordered per-worker checksum strings): f44133acb2125343a9e88619b9977f0381ccb973ce0176376282cb806950d064.

This combined digest is a digest of the ordered checksum receipts, not a SHA-256 hash of a single concatenated raw output array.

## Transport and security boundaries

This first experiment passes messages between workflow stages using GitHub Actions artifacts. It is not a live runner-to-runner network and does not itself validate the existing MatrixFlow reverse-link transport.

The experiment is deliberately constrained:

- Only the four workers explicitly listed in the workflow are enrolled.
- Each worker receives one fixed 64 KiB task.
- The controller cannot send arbitrary shell commands or dynamically supplied executable code.
- No inbound service, port scanning, general network forwarding, host persistence, covert replication, or user-data access is involved.
- No system-wide resource changes are made.
- Each worker process and runner job ends with its workflow execution.

MatrixFlow already has separate authenticated outbound reverse-link and multi-worker overlay prototypes in experiments/network_node. A later stage can carry this same bounded task protocol over that transport, with explicit worker authentication, operation allowlists, per-worker and global quotas, audit events, run-scoped task IDs, and a defined shutdown condition.

## What this proves — and what it does not

This pilot demonstrates a working distributed control loop:

1. Discover a heterogeneous worker.
2. Describe its capabilities.
3. Select a compatible computation layout.
4. Dispatch bounded work.
5. Execute MatrixFlow FP4 logic locally.
6. Collect receipts.
7. Independently verify the distributed result.

It does not prove a production distributed scheduler, persistent compute service, direct peer network, RDMA, or a performance gain from the GhostMesh run's cell layout. The worker timings are useful baseline telemetry; they do not replace a controlled per-worker A/B benchmark.

The most useful next engineering step is to replace the artifact message bus with the existing authenticated MatrixFlow reverse-link fabric while preserving the bounded task protocol and independent global verification. This will test whether the same adaptive control plane can operate across actual remote worker channels rather than only across GitHub Actions job boundaries.
