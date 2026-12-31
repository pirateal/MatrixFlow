# Multi-Architecture Kernel Programme

## Objective

Bring each MatrixFlow computational architecture to an independently executable kernel stage. A kernel is judged first by its native semantics, correctness, composability and ability to participate in MatrixFlow—not by whether it is faster than conventional integer or floating-point operations.

This programme extends existing experiments. It does not replace them, flatten their semantics into one representation, or merge experimental work into `main`.

## Kernel acceptance contract

Every architecture must eventually provide:

1. **Native state** — a documented representation with validation and explicit invariants.
2. **Native primitives** — operations defined in the architecture's own mathematical model.
3. **Composition** — primitives can be combined into a larger operation or circuit.
4. **Executable workload** — a deterministic end-to-end example with a reference result.
5. **Verification** — exhaustive tests where the state space permits, otherwise seeded property/random tests and boundary tests.
6. **Interoperability** — a documented adapter to at least one other MatrixFlow kernel, with conversion and information-loss rules made explicit.
7. **Portable execution** — x86-64 and ARM64 builds/tests where the implementation language supports them.
8. **Evidence** — source revision, runner architecture, CPU/cache inventory, test results and benchmark records. Timing is descriptive, not a pass/fail gate.

A kernel may be correct and useful even when it is slower. Performance is recorded as a characteristic, not used to erase an architecture's distinct benefits.

## Workstreams

| Workstream | Existing starting point | Kernel-stage work |
|---|---|---|
| MatrixFlow FP4 logic | FP4 fabric, truth-table descriptors, composed circuits and native SIMD kernels | Stabilise native state/operation API, circuit composition, exact semantics and cross-ISA verification |
| Babylonian S60 | `experiments/babylonian_s60/`, including exact arithmetic, six-plane bridge and native execution-engine experiments | Consolidate the native S60 kernel API, arithmetic/matrix workloads, six-plane semantics and FP4 adapter |
| MCCE | `experiments/cache_compute/` on `matrixflow-cache-expansion-fp4-fabric-v2` | Make cache planning/execution a reusable execution service for other kernels; preserve A/B/C/D comparison |
| 4D lattice | MCCE strategy D and multidimensional experiments | Formalise coordinate mapping, traversal, neighbourhoods, layout invariants and executable workloads |
| 6D lattice | Multidimensional fabric experiments | Define dimension/stride/address semantics and native operations before optimisation |
| CCA / crystalline computation | Existing CCA and holographic research experiments | Recover the precise state model and transformation rules; turn validated operations into composable kernels |
| Hexadecimal matrix | Existing hexadecimal representation experiments | Define native digit/state semantics, matrix operations and adapter rules |
| Matrix Cylinder | Existing cylinder experiments | Define wrap/boundary semantics, neighbourhood operations and composition |
| Nonlinear matrix | Existing nonlinear transformation experiments | Define state transitions, determinism, composition and reference workloads |

The list deliberately distinguishes computational architectures from execution services and data layouts. MCCE is shared infrastructure; 4D/6D layouts may become independent kernels only where they have native operations and semantics beyond storage order.

## Parallel runner qualification: first wave

The first automated wave runs four independent GitHub-hosted jobs in parallel:

- Babylonian S60 on Ubuntu x86-64 and Ubuntu ARM64.
- FP4 + MCCE (including its 4D lattice strategy) on Ubuntu x86-64 and Ubuntu ARM64.

The workflow checks out each workstream's existing experimental branch into its own job. It does not copy or merge source between branches. Each job runs the source branch's existing correctness gates and uploads machine-readable evidence. The integration branch remains isolated from `main`.

This first wave is a qualification baseline, not a declaration that all listed architectures are already at kernel stage. Later waves add the CCA, hexadecimal, cylinder, nonlinear and 6D streams after their actual source/test entry points are identified.

## Development sequence

- **K0 — Contract:** native representation, invariants, primitive list and test oracle documented.
- **K1 — Native kernel:** executable primitives and deterministic tests.
- **K2 — Composable engine:** complete workload, state lifecycle and independent execution.
- **K3 — Connected kernel:** adapters, cross-kernel workloads and explicit conversion semantics.
- **K4 — Portable qualification:** x86-64/ARM64 evidence, runner/cache inventory and reproducible artifacts.

No speed threshold is required at any gate. Correctness, semantics and completeness are the gates.

## Guardrails

- Do not modify or merge to `main` without explicit approval.
- Preserve the original experimental branches as source-of-truth workspaces.
- Do not claim an FPGA implementation or physical clock-cycle elimination; CPU execution reproduces programmable circuit models and cache-local execution.
- Do not silently translate an architecture into binary integer arithmetic and call that its native kernel.
- Keep numerical correctness, conversion loss, overflow, rounding and boundary behaviour explicit.
- Reuse the existing MatrixFlow networking and runner infrastructure for later distributed kernel tests; do not invent a second network fabric.
