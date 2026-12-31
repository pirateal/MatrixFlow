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

## Architecture and engine workstreams

| Workstream | Existing starting point | Kernel-stage work |
|---|---|---|
| MatrixFlow FP4 logic | FP4 fabric, truth-table descriptors, composed circuits and native SIMD kernels | Stabilise native state/operation API, circuit composition, exact semantics and cross-ISA verification |
| Babylonian S60 | `experiments/babylonian_s60/`, including exact arithmetic, six-plane bridge and native execution-engine experiments | Consolidate the native S60 kernel API, arithmetic/matrix workloads, six-plane semantics and FP4 adapter |
| MCCE | `experiments/cache_compute/` on `matrixflow-cache-expansion-fp4-fabric-v2` | Make cache planning/execution a reusable execution service for other kernels; preserve A/B/C/D comparison |
| 4D lattice | MCCE strategy D; 4D holographic address/memory experiments | Formalise coordinate mapping, traversal, neighbourhoods, layout invariants and executable workloads |
| Six-axis / 6D lattice | `experiments/moe_expert_v1/six_axis_braid.py`, CP decomposition and six-axis contraction | Separate native six-axis tensor semantics from model-specific compression; compose projection and stateful operations |
| Event-driven nonlinear lattice | `experiments/moe_expert_v1/clockless_hyperlattice.py` and tests | Formalise event scheduling, topology, convergence, state transitions and composition; this is a discrete software scheduler model, not transistor-level asynchronous hardware |
| Toroidal FP4 lattice | `experiments/computational_architecture/fp4_2d_torus.cpp` | Qualify 8×8 wraparound topology, four bit-plane state, GF(16)-based nonlinear update and exact scalar-vs-bit-sliced equivalence |
| Four-bit algebra kernel | `experiments/computational_architecture/four_bit_algebras.py` | Exhaustively distinguish Z16, GF(2)^4 bitwise operations and GF(16) field arithmetic; never conflate these with IEEE FP4 |
| Contractive nonlinear feedback | `experiments/computational_architecture/nonlinear_feedback_lattice.py` | Qualify recurrent fixed-point semantics, contraction bound, convergence, reference output and operation accounting |
| Holographic associative memory | `experiments/holographic_memory/` | Qualify 4D address generation, associative trace recall, exact-tag verification, lossless payload tier and LUT read head |
| Computational wave optics | `experiments/computational_wave_optics/` and multi-plane diffractive network | Qualify complex-field propagation, phase operators, interference/reconstruction and composed optical transforms; retain scalar-model limits |
| Reversible multidimensional storage | `experiments/reversible_storage/` | Qualify exact FP4-symbol lattice transforms, nibble packing, integer 5/3 wavelets and encode/decode composition |
| Virtual volume-holographic channel | `experiments/volume_holographic_storage/` | Qualify coherent page multiplexing, address selection, ECC, calibration, spatial channel and exact recovery |
| CCA / crystalline computation | CCA research is referenced in project history; its precise current source entry point has not yet been located in the inspected branch trees | Recover the authoritative state model, algebra and transformation rules before implementing a new kernel |
| Hexadecimal matrix | No authoritative implementation/test entry point identified in the inspected branch trees | Recover digit semantics, matrix operations, overflow and conversion rules before coding |
| Matrix Cylinder | `experiments/matrix_cylinder_kernel/` | K1 topology prototype: bounded row axis, periodic circumference, 4-bit Z16 local stencil and explicit neighbour/boundary rules; provisional until compared with the original Matrix Cylinder specification |

The list deliberately distinguishes computational architectures from execution services, storage/channel experiments and data layouts. MCCE is shared infrastructure. A representation or layout becomes an independent kernel only when it has native operations and semantics beyond storage order.

## Parallel runner qualification: wave 1

Workflow: `.github/workflows/matrixflow-multi-architecture-kernel.yml`.

Run 52926147924 passed all five jobs:
- Babylonian S60 x86-64.
- Babylonian S60 ARM64.
- FP4 + MCCE + 4D lattice x86-64.
- FP4 + MCCE + 4D lattice ARM64.
- Combined evidence-presence verification.

The source implementations were checked out from their existing experiment branches; no source was copied into or merged with `main`.

## Parallel runner qualification: wave 2

Workflow: `.github/workflows/matrixflow-multi-architecture-kernel-wave2.yml`.

Twelve independent x86-64/ARM64 runner jobs are launched across six existing workstreams:
- Six-axis CP tensor and event-driven nonlinear hyperlattice.
- 4D holographic associative memory and FP4-LUT read head.
- Computational wave optics and multi-plane diffractive network.
- Reversible FP4 lattice storage and integer wavelet.
- Virtual volume-holographic channel, ECC and spatial channel.
- Exhaustive four-bit algebra, 8×8 toroidal FP4 lattice and contractive nonlinear feedback lattice.

These jobs reuse the source branches that already contain the experiments. Their results must be reported separately; successful tests qualify the existing implementation, not every conceptual architecture in the programme. Run 52927250826 passed the ten original wave-2 jobs on both ISAs. That campaign exposed two mismatches in the six-axis feedback test fixture (rank/axis shape and input shape); both were corrected on this programme branch. Corrected run 52927536679 and repeat run 52927575007 both passed all twelve x86-64/ARM64 jobs, including the additional four-bit algebra, toroidal FP4 and contractive nonlinear feedback workstream.

## Discovery gaps requiring original architecture specifications

Repository branch trees and tracked filenames were inspected for CCA/crystalline computation, hexadecimal matrix and Matrix Cylinder. The CCA source algebra remains unresolved, so it is held at K0 rather than inventing a substitute algorithm. Hexadecimal matrix and Matrix Cylinder now have small, tested K1 candidate kernels based on explicit provisional semantics. Those candidates must be reconciled with the original designs before being promoted to K2.

## Parallel runner qualification: wave 3

Workflow: `.github/workflows/matrixflow-multi-architecture-kernel-wave3.yml`.

Four independent x86-64/ARM64 runner jobs qualify the hexadecimal matrix and Matrix Cylinder candidate kernels. A separate documentation-integrity job ensures CCA remains marked K0 until its original algebra and reconstruction rules are recovered. Run 52928466584 passed all five jobs. The first run exposed an incorrect negative-dimension test case in the HexMatrix test oracle; the case was corrected and the complete x86-64/ARM64 rerun passed. These are candidate kernels, not a claim that the historical designs have been fully reproduced.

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
- Distinguish virtual/sampled holographic models from physical optical systems.
- Reuse the existing MatrixFlow networking and runner infrastructure for later distributed kernel tests; do not invent a second network fabric.


## Research dossier

The reverse-engineering and literature baseline is now preserved in
`docs/architecture/MATRIXFLOW_ARCHITECTURE_RESEARCH_DOSSIER.md`.
It records published mathematical foundations, source references, the distinction
between published evidence and MatrixFlow implementation evidence, formal
contracts, unresolved CCA/hex-matrix/Matrix-Cylinder questions, and the next
research queue. Initial dossier commit:
`66d6476344e621e0189bf6f19d71f1e5f63f9161`.


## Historical architecture recovery and semantic qualification

The reverse-engineering pass recovered the original three-architecture laboratory
from the historical S60 branch. Its FP4, hex-matrix and multidimensional designs
are alternative representations of the same eight-register, 256-byte, 8-bit ISA,
not three independent instruction sets. The original hex representation uses a
4x4 register-nibble matrix and 16x16 byte-addressed RAM; the multidimensional
representation uses 2x2x4 register nibbles and 2x16x16 RAM nibbles.

This corrects the earlier prototype interpretation: the generic Z16
`hex_matrix_kernel` remains an algebra sandbox and must not be mistaken for
the recovered historical hex-machine representation.

New durable research artefacts:
- `docs/architecture/MATRIXFLOW_ARCHITECTURE_RESEARCH_DOSSIER.md`
- `docs/architecture/ARCHITECTURE_SOURCE_RECOVERY.md`
- `docs/architecture/MATRIXFLOW_KERNEL_SEMANTIC_REGISTRY.json`
- `experiments/three_architecture/state_models.py`
- `experiments/three_architecture/test_state_models.py`

A dedicated x86-64/ARM64 semantic qualification workflow was added:
`.github/workflows/matrixflow-architecture-semantic-qualification.yml`.

Run `52929817460`:
https://github.com/pirateal/MatrixFlow/actions/runs/52929817460

Both x86-64 and ARM64 jobs completed the semantic registry validation and
exhaustive Python test suite successfully. The x86-64 job was still completing
runner cleanup when this record was written; the test and metadata steps were
already successful. The tests cover all 256 byte values in every register and
memory address, all 65,536 ADD4 input pairs, common ISA operations, and
cross-representation canonical packet round trips.


## Deeper computational-architecture source recovery

A wider historical branch sweep found the extensive `mf-computational-architecture`
research tree. It contains a mature 4D weighted FP4/GF(16) lattice line, rather
than only the newer candidate kernels. The recovered work includes:

- Passes 10–13: 2D, 3D and 4D toroidal meshes with global cross-tile neighbour exchange.
- Pass 14: heterogeneous weighted 4D lattice, eight directional GF(16) weights and nonlinear inverse-affine S-box.
- Pass 22: topology and directional operator coefficients separated into independently replaceable data.
- Passes 23–30: exact dirty-frontier/delta propagation and measured sparse/dense control.
- Passes 42–50: GF(16) arithmetic alternatives, ANF S-box, packed end-to-end paths, LLC working-set studies and persistent-worker partitioning.

The 4D global lattice uses 2x2x4x4 tiles, 64 nodes per tile, and four 64-bit bit planes. The 4D topology wraps on all four axes and each node has eight orthogonal neighbours. The weighted recurrence uses GF(16) with polynomial (x^4+x+1), then a nonlinear inverse-affine S-box.

The historical Pass14 report records 1,327,104 nodes and exact state agreement between a scalar oracle and bit-sliced kernel. The recorded 81.875x ratio is specifically against the scalar byte-per-node reference, not an optimized SIMD implementation. Later Pass45 reports a full packed ANF path with conversion included and exactness checks; those ratios are likewise tied to the documented baseline and hosted CPUs. Speed remains evidence, not an acceptance gate.

The event-driven sparse work must be interpreted carefully: the background trajectory is still computed; only the extra perturbed candidate frontier is sparse. The project documents this limitation and does not claim the sparse percentage is total-work reduction.

The semantic registry has been expanded to include the global 2D/3D toroidal meshes, weighted 4D lattice and event-driven 4D delta execution.

Source recovery record: `docs/architecture/ARCHITECTURE_SOURCE_RECOVERY.md`.


### Semantic qualification follow-up

The reference machine was extended to cover independent-lane vector ADD4, input gathering before destination writes, and conditional branch taken/not-taken semantics. The expanded x86-64 and ARM64 qualification passed:

- Run `52930096243`: https://github.com/pirateal/MatrixFlow/actions/runs/52930096243
- Both architecture jobs passed the registry check and complete exhaustive test suite.
- The suite covers all byte values through every register and RAM address, all 65,536 ADD4 input pairs, vector-lane memory semantics, branch conditions and canonical cross-layout packet round trips.

The latest general multi-architecture documentation qualification also passed:
- Run `52930109766`: https://github.com/pirateal/MatrixFlow/actions/runs/52930109766


## Weighted 4D lattice source audit

A source-level and mathematical audit is now recorded in [WEIGHTED_4D_SOURCE_AND_MATHEMATICAL_AUDIT.md](WEIGHTED_4D_SOURCE_AND_MATHEMATICAL_AUDIT.md). The audit recovers the Pass14 core, Pass16 AVX2 byte path, Pass45 conversion-inclusive harness and Pass36 packing dependency. It formalizes the GF(16) update rule, 2×2×4×4 tile layout, periodic 4D topology, coefficient-residue reduction and S-box implementation lineage.

Important engineering gates from the audit:
- Exhaustively compare all 16 S-box inputs across scalar, inverse-based bit-sliced, direct ANF and shared ANF forms.
- Add a programme-owned independent global-coordinate oracle and boundary-heavy tests.
- Add a portable non-AVX2 implementation and qualify it on x86-64 and ARM64.
- Preserve serial deterministic semantics before introducing tile-parallel execution and per-step barriers.
- Keep the 4D lattice distinct from CCA until an authoritative formal specification establishes a connection.

The historical Pass45 11–12× ratios remain descriptive runner-specific results. They are not architecture acceptance gates and do not establish physical cache residency.


## Independent weighted-4D reference and portable kernel

The weighted-4D workstream now includes:
- `experiments/computational_architecture/weighted_4d_reference.py`: independent flat global-coordinate Python oracle with explicit periodic wrapping.
- `test_weighted_4d_reference.py`: deterministic side-2/two-step golden digest and input validation.
- `weighted_4d_portable.cpp`: architecture-neutral C++17 scalar kernel, no AVX2 intrinsics, with a deterministic FNV-1a fixture.
- Semantic workflow steps for the Python oracle and strict C++17 build/run on both Ubuntu x86-64 and ARM64.

A review found and corrected an initial transcription error in the Pass46 shared ANF test equations. The corrected direct and shared ANF forms match the scalar S-box for all 16 inputs. The exact correction and rationale are documented in the weighted-4D audit.

The completed run 52931533783 passed the earlier exhaustive GF(16)/S-box and three-representation tests on both x86-64 and ARM64. It predates the independent global-coordinate oracle and portable C++ steps; those newest steps remain pending runner confirmation and must not be reported as cross-architecture passed yet.


## Weighted 4D kernel: portable differential and parallel milestone

The independent flat Python reference and portable C++17 kernel are now
qualified on Ubuntu x86-64 and ARM64. The C++ kernel also includes a
deterministic parallel execution path with disjoint output ownership and a
join barrier after each iteration. Its serial and four-worker outputs match
exactly, including the pinned FNV-1a fixture.

A pinned-source differential harness checks the portable C++ result against
three historical Pass14-family implementations: scalar, bit-sliced and
shared-ANF/coefficient-table bit-sliced. It passes at both side 2 (1,024
nodes) and side 3 (5,184 nodes), for two iterations, on both x86-64 and
ARM64. Side 3 specifically exercises distinct positive and negative
neighbouring tiles instead of only the side-2 tile-address alias case.

Evidence:
- [Run 52932691959 — serial/parallel portable C++ equality](https://github.com/pirateal/MatrixFlow/actions/runs/52932691959).
- [Run 52933001731 — historical scalar/bit-sliced/ANF differential, side 2 and side 3](https://github.com/pirateal/MatrixFlow/actions/runs/52933001731).

The next interface milestone is specified in
`docs/architecture/KERNEL_CONTRACT_AND_ADAPTER_INTERFACE.md`. It defines a
shared descriptor/invocation/result envelope while leaving each architecture's
state domain, algebra, topology and operator native. It deliberately does not
create a new transport: distributed invocation will bind to the existing
authenticated MatrixFlow networking fabric after descriptor validation,
serialization and adapter exactness are implemented.


## First executable architecture-neutral invocation contract

A versioned outer kernel contract now exists in
`docs/architecture/KERNEL_CONTRACT_AND_ADAPTER_INTERFACE.md`. The first
machine-readable kernel descriptor is
`experiments/computational_architecture/weighted_4d_kernel_descriptor.json`.
The Python contract module validates descriptors and invocation versions;
the weighted 4D adapter accepts native serialized GF(16) buffers, invokes the
independent reference and returns a typed result envelope.

The descriptor and adapter tests passed on both x86-64 and ARM64 in run
[52933487089](https://github.com/pirateal/MatrixFlow/actions/runs/52933487089).
This is a local invocation milestone only. Remote execution, canonical
transport encoding, a second architecture adapter and network integration
remain future gates. The existing MatrixFlow authenticated networking fabric
remains the planned transport; no second network is being created.


## Canonical invocation/result wire format

The generic Python contract now has deterministic UTF-8 JSON/Base64
serialization for invocation and result envelopes in
`experiments/computational_architecture/kernel_wire.py`. It validates
versioned schemas and strictly decodes payloads. Invocation and result
round-trips, stable re-encoding, malformed Base64 and unsupported schema
rejection all passed on x86-64 and ARM64 in
[run 52933649462](https://github.com/pirateal/MatrixFlow/actions/runs/52933649462).

This completes the first local contract + native adapter + wire-envelope
slice. It does not yet provide a remote execution service or distributed
scheduler. The next architecture milestone is a second mathematically
different kernel descriptor/adapter and exactness-aware adapter tests; after
that, the envelope can be bound to existing MatrixFlow authenticated
bidirectional networking.


## Second native kernel adapter: Babylonian S60

The common invocation and wire contract now has a second native kernel:
exact unsigned base-60 positional addition. Its descriptor and adapter are
separate from the GF(16) weighted 4D lattice and retain base-60 digit validity,
most-significant-first order and carry semantics. The implementation is
traceable to the existing S60 source branch at pinned commit
`743f3a806893bbf94048dd425f17ffd2d0b7c6ce`.

The adapter's carry fixture `[59,59] + [0,1] = [1,0,0]`, reserved digit
rejection and canonical wire round trip passed on x86-64 and ARM64 in
[run 52933974365](https://github.com/pirateal/MatrixFlow/actions/runs/52933974365).

This is a second independently executable kernel under the same outer
contract, not yet a cross-kernel operation. No conversion between GF(16) and
S60 has been asserted. The next step is to define and test explicit adapter
mappings (including loss/inverse semantics) only where a real workload needs
them, then add a local kernel registry/dispatcher before networking.


## Local registry/dispatcher for two native kernels

A local `KernelRegistry` now registers versioned descriptors and explicit
executor functions, validates invocations, dispatches by kernel ID and checks
result identity/version. The same registry runs the weighted 4D GF(16) kernel
and unsigned Babylonian S60 positional addition without normalizing their
mathematics into one data type.

Both adapters and registry dispatch passed on x86-64 and ARM64 in
[run 52934154679](https://github.com/pirateal/MatrixFlow/actions/runs/52934154679).
The path is now descriptor → invocation → wire envelope → registry → native
adapter → result. This is local dispatch only; remote execution and network
binding remain unimplemented.

The next stage is to define explicit, workload-driven adapters between kernels
where meaningful, record whether each mapping is bijective/lossy and prove
round trips where an inverse is claimed. After that, build the local execution
service boundary and bind it to the already-established MatrixFlow worker
network rather than creating a new transport.
