# MatrixFlow GhostMesh — Project 2501-inspired safe compute experiment

GhostMesh turns the useful engineering analogy into a consent-based compute fabric: enrolled workers describe their own capabilities, a coordinator assigns bounded work, and the collective result is independently verified.

## The analogy

| Fictional capability | Benign MatrixFlow counterpart |
|---|---|
| Infiltrates connected hosts | Explicitly enrolled GitHub Actions worker jobs |
| Uses host resources | Runs a predeclared FP4 task inside each job |
| Understands the host | Read-only CPU, cache, architecture and SIMD inventory |
| Adapts to different hosts | Capability-based lattice selection and task placement |
| Coordinates many hosts | Coordinator creates a four-worker task plan |
| Shared memory | Run-scoped task ledger and artifact receipts |
| Diversity | x86-64 and ARM64 workers use different execution layouts |
| Self-evolution | Not implemented; measured results inform later tuning |

There is no sentience claim. The analogy is the control plane: discovery, task dispatch, local execution, coordination, and feedback.

## First pilot

Workflow: .github/workflows/matrixflow-ghostmesh.yml

1. Four explicitly enrolled GitHub runner jobs collect read-only inventories.
2. The coordinator verifies the reported architectures and creates a dynamic task matrix.
3. Each worker receives a disjoint 64 KiB slice of one deterministic workload.
4. The scheduler selects a 16x16 4D cell only when an x86-64 worker reports AVX-512 and at least 32 MiB visible L3. Other profiles use the flat reference path.
5. Each worker runs MatrixFlow's runtime-selected packed-FP4 kernels and XOR stage.
6. Every worker checks all outputs against a scalar reference.
7. The coordinator independently reruns each slice in flat mode, compares checksums, and verifies complete non-overlapping coverage.

## Workload

- Independent packed FP4 lane addition: A + B -> SUM, CARRY1.
- Bytewise transform: MIXED = SUM XOR C.
- Independent packed FP4 lane addition: MIXED + D -> OUT, CARRY2.

Each byte contains two independent FP4 lanes. The scalar checker validates both lanes and both carry flags.

## Message transport and limits

This first pilot uses GitHub Actions artifacts between discovery, planning, execution and verification jobs. It does not create a persistent live network between runners. MatrixFlow's existing authenticated reverse-link and four-worker overlay remain separate transport components; a later stage can carry the same bounded task protocol over that fabric.

The experiment has four enrolled workers, one 64 KiB task per worker, no arbitrary shell-command dispatch, no inbound listeners, no port scans, no persistence, no covert replication, no user-data access, and no system-wide resource changes. Jobs end with the workflow.

## Evidence

Inspect the workflow's Discover, Plan, Worker and Verify jobs. The matrixflow-ghostmesh-report artifact contains the benchmark report and ghost-ledger.jsonl, documenting discovery, scheduling, receipts and final verification.
