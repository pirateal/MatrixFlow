# Architecture Source-Recovery Report

**Date:** 2026-12-31  
**Branch:** `matrixflow-multi-architecture-kernel-v1`  
**Purpose:** work backwards from extant MatrixFlow artefacts before inventing new mathematical definitions.

## 1. Confirmed source recovery

### 1.1 Original three-architecture laboratory

Located and inspected the historical source:
- `experiments/three_architecture/README.md`
- `experiments/three_architecture/benchmark.py`
- `experiments/three_architecture/native_benchmark.c`
- `experiments/three_architecture/validate_native_results.py`

These files describe three representations of the same small computer, not three unrelated instruction sets:

1. **FP4:** packed 4-bit cells, two per byte, nibble-level carry.
2. **Hex matrix:** 4x4 register digit matrix and 16x16 address matrix, with hexadecimal-cell carry.
3. **Multidimensional:** 2x2x4 register tensor and 2x16x16 RAM tensor, with carry propagation between nibble planes.

They share a common architectural contract: eight 8-bit registers, 256 byte-addressable memory locations, and the same LOAD/STORE, immediate load, ADD, ADD4, VADD4, XOR, compare, conditional branch and HALT semantics. The README documents exhaustive checking of all 65,536 ADD4 byte-pair inputs, both branch paths, and a canonical packet round trip FP4 -> hex -> multidimensional -> FP4.

**Research consequence:** the hex matrix and multidimensional tracks must first be reconstructed as alternative representations of one common machine state and ISA. A generic Z16 matrix-arithmetic library is not a substitute for that historical machine representation. The new `experiments/hex_matrix_kernel/` is useful as an algebra sandbox, but its current semantics are not yet the original hex-matrix architecture.

The README also explicitly describes the original stage as a software representation/execution experiment, not physical FPGA gates, not a physical asynchronous circuit, and not guaranteed cache residency.

### 1.2 Classical stored-program comparison

Located `von_neumann/ARCHITECTURE.md`. It describes a deliberately small 8-bit stored-program reference machine, then proposes candidate MatrixFlow mappings for memory, PC, instruction register, decoder, register file, ALU, control, bus, cache and I/O.

This is a useful reference model for comparison. It is not proof that MatrixFlow's alternatives are already a new physical CPU architecture. Its own notes correctly distinguish event-driven software simulation from physical asynchronous circuitry.

### 1.3 Babylonian S60 original research and engineering plan

Located and inspected:
- `docs/babylonian/BABYLONIAN_COMPUTING_RESEARCH.md`
- `docs/babylonian/S60_ARCHITECTURE_SPLIT_RESEARCH_PLAN.md`
- `docs/babylonian/S60_PHASE2_ARCHITECTURE_PLAN.md`

Important recovered semantics:
- digits 0..59;
- explicit modern sign/scale metadata for fixed-point work;
- exact terminating reciprocal classification by reduced denominator factors 2, 3 and 5;
- two FP4 nibbles can encode one digit (one byte total), but this is not IEEE floating-point FP4;
- packed six-bit, byte-digit, packed-word and FP4-pair representations are separate candidates;
- MCCE and the existing FP4 bridge are to be reused, not duplicated.

The original research correctly treats speed as an empirical result, not an assumption that base 60 is faster.

### 1.4 Existing architecture notes

Located `MatrixFlow_AI_Assisted_Directory/docs/architecture.md` and the root-level `Cyber Brain Architecture` document. These are high-level concept notes about matrix engines, embeddings, audio DSP and learning loops. They do not define a sufficiently formal kernel algebra or a testable CCA definition.

## 2. Important correction to the current prototype plan

The current `experiments/hex_matrix_kernel/hex_matrix.py` defines matrices over the ring Z/16Z, with XOR as a separate operation. This is mathematically coherent and exhaustively tested for its declared symbol-pair operations, but the recovered original three-architecture README defines a **machine representation** with nibble carry and matrix-organized registers/RAM.

These are related but distinct tracks:
- retain the current generic Z16 matrix kernel as an algebra experiment;
- reconstruct the historical hex-matrix machine representation from `native_benchmark.c`;
- compare both only where their declared semantics overlap.

Similarly, the current Matrix Cylinder kernel defines one plausible open-axis/periodic-axis topology. No authoritative historical Cylinder definition has yet been recovered, so its status remains provisional.

## 3. Search boundary and remaining unknowns

Inspected the multi-architecture branch tree and the historical Babylonian branch tree. The latter contains the three-architecture lab, S60 research and von Neumann reference files listed above. No CCA whitepaper or canonical Matrix Cylinder specification was identified in those inspected trees.

This is a bounded repository search, not proof that no document exists anywhere in the repository history or on an uninspected branch. Next sweep should inspect:
- all remaining branch trees and branch-specific architecture directories;
- commit history for the three-architecture files and CCA terms;
- GitHub issues and workflow artifacts that may preserve source examples;
- old image/PDF attachments and diagrams, including the tracked `Architecture.png`.

## 4. Next engineering steps

1. Add a common reference-machine state type and golden ISA semantics.
2. Build independent encode/decode functions for FP4, hex-matrix and multidimensional representations.
3. Require state equivalence after every instruction, not only final checksum.
4. Verify all arithmetic/carry and branch conditions exhaustively.
5. Preserve the canonical packet round trip and add corruption/invalid-state cases.
6. Keep Z16 algebra sandbox separate from the hex-matrix machine representation.
7. Do not promote CCA or Matrix Cylinder beyond K0/K1 until their native definitions are recoverable.

## 5. Primary literature used in the research baseline

- Kari (2005), cellular automata theory and reversibility, DOI: https://doi.org/10.1016/j.tcs.2004.11.021
- Plate (1995), Holographic Reduced Representations, DOI: https://doi.org/10.1109/72.377968
- Lin et al. (2018), diffractive deep neural networks, DOI: https://doi.org/10.1126/science.aat8084
- Calderbank, Daubechies, Sweldens & Yeo (1998), integer-to-integer invertible wavelet transforms, DOI: https://doi.org/10.1006/acha.1997.0238
- Aaboe, Babylonian mathematics, *The Cambridge Ancient History*: https://www.cambridge.org/core/books/abs/cambridge-ancient-history/babylonian-mathematics-astrology-and-astronomy/57E3BD48E8A7C2B70E7F574733109462
- MathWorld, finite fields: https://mathworld.wolfram.com/FiniteField.html



## 6. Major additional recovery: computational architecture branch

A deeper branch sweep found `mf-computational-architecture` and its extensive
`experiments/computational_architecture/` research history. This is a much more
substantial computational architecture track than the provisional prototypes
alone suggested. Its architecture is an explicit multidimensional local-update
fabric with distinct state algebra, topology and operator fields.

### 6.1 Four-bit algebra is fully specified

Pass 4 defines and exhaustively distinguishes:
- Z16, the ring of integers modulo 16;
- GF(2)^4, four independent Boolean bit planes;
- GF(16), represented using the irreducible polynomial (x^4+x+1) (0x13);
- floating-point FP4, which is a separate encoding family and must not be confused with the above.

The historical pass reports five 16x16 operator tables, all 16^3 GF(16)
associativity triples, eight Z16 units, and inverses for all 15 nonzero GF(16)
elements. It reports that the operator tables are not interchangeable.

### 6.2 Toroidal meshes are already global, not only local prototypes

The source sequence includes:
- Pass 10: independent 8x8 toroidal tiles;
- Pass 11: globally connected 2D torus with cross-tile boundary exchange;
- Pass 12: globally connected 3D torus with six-neighbour exchange;
- Pass 13: globally connected 4D torus with eight-neighbour exchange;
- Pass 14: heterogeneous weighted 4D lattice.

The 4D tile shape is 2x2x4x4 (64 nodes) with four 64-bit planes. Its global coordinates are periodic on all four axes. Pass 14 combines the prior state, external input and eight direction-specific GF(16)-weighted neighbour values, then applies a nonlinear inverse-affine GF(16) S-box.

Pass 14 records a successful 1,327,104-node exact-state comparison: 664.666188 ms scalar byte-per-node oracle versus 8.118064 ms bit-sliced kernel (81.875x in that historical run). The source explicitly limits the claim: the reference is scalar global-coordinate code, not optimized SIMD, and the coefficients are deterministic test weights, not trained neural weights. Treat this as a valid historical result for that comparison, not as a general hardware speedup.

### 6.3 Topology and operator field were deliberately separated

Pass 22 stores eight 16-bit neighbour indices separately from eight 8-bit GF(16) directional coefficients. The topology is immutable while the operator coefficient field can be replaced independently. The recorded timings were effectively tied; the significance is reconfiguration semantics, not speed.

### 6.4 The 4D lattice has a substantial optimization and systems research trail

Passes 42–50 include GF(16) multiplier alternatives, S-box algebraic-normal-form implementation, packed end-to-end execution, LLC residency, persistent-worker parallelism and tile partitioning.

Notable lessons:
- Pass 42's precomputed matrix-mask GF(16) multiplier was slower than the compact xtime recurrence on both GCC and MSVC; it was correctly rejected.
- Pass 43's linear squaring identity was mathematically exact but approximately neutral/slightly slower; it was not promoted.
- Pass 45 measured the full packed ANF route including conversion, with exact output checks. Historical hosted-runner results report about 11.5–12.3x versus the explicit AVX2 byte reference for that particular recurrence. These are workload/runner-specific, not general MatrixFlow speed claims.
- Pass 48 measured around reported LLC boundaries, but explicitly did not claim that payload accounting proves cache residency or substitute for hardware performance counters.
- Pass 49 found worker-count and compiler dependence. Pass 50's flat per-tile partition was rejected after MSVC results regressed; the nested-loop partition remained preferable across the tested compilers.

### 6.5 Event-driven delta computation is a separate execution model

Pass 23 computes exact changed-tile frontiers relative to a shared background trajectory. It does not avoid computing that background trajectory. Its reported 1.1399% is the fraction of additional perturbed candidate tile-iterations, not total system work or a standalone speedup.

Pass 30 adds a measured cost-aware sparse/dense decision. Its own report characterizes the measured timings as near parity, not a major performance improvement. This is a valuable exact scheduling mechanism, but it must not be described as fully asynchronous hardware.

### 6.6 What this means for CCA

The recovered 4D fabric has real mathematical structure: a finite field, a periodic multidimensional topology, weighted local interactions, nonlinear state transitions, and exact bit-sliced implementations. It is a strong candidate foundation for further MatrixFlow computational architecture work.

However, the inspected source does not establish that this 4D weighted lattice is identical to the historical term CCA or that it implements every CCA claim such as “lossless logical amplification” or “pre-Neumann computation.” Keep the 4D lattice as its own documented architecture until a primary CCA definition or a derivation connecting the concepts is established.

## 7. Updated engineering direction

1. Promote the recovered weighted 4D GF(16) lattice as a first-class architecture in the semantic registry.
2. Preserve the original global topology, field polynomial, S-box, coefficient generation and scalar oracle.
3. Reuse its proven bit-sliced and MCCE work rather than rebuilding a competing 4D fabric.
4. Add architecture adapters around the actual semantic domains; do not flatten all state into Z16.
5. Continue CCA source recovery independently.
6. Treat speed claims as historical measurements with their exact baselines and measurement boundaries attached.


## 8. Immutable source provenance

The following source locations were inspected at these branch heads. Use the commit-pinned links so later branch movement cannot silently change the evidence:

- Three-architecture lab branch commit `d84ea6bf56ed6fb3c327ff1e0ff53634bb38b942`:
  - [README and architecture contract](https://github.com/pirateal/MatrixFlow/blob/d84ea6bf56ed6fb3c327ff1e0ff53634bb38b942/experiments/three_architecture/README.md)
  - [Native C implementation](https://github.com/pirateal/MatrixFlow/blob/d84ea6bf56ed6fb3c327ff1e0ff53634bb38b942/experiments/three_architecture/native_benchmark.c)
- Babylonian S60 branch commit `743f3a806893bbf94048dd425f17ffd2d0b7c6ce`:
  - [Babylonian computing research](https://github.com/pirateal/MatrixFlow/blob/743f3a806893bbf94048dd425f17ffd2d0b7c6ce/docs/babylonian/BABYLONIAN_COMPUTING_RESEARCH.md)
  - [S60 phase 2 representation plan](https://github.com/pirateal/MatrixFlow/blob/743f3a806893bbf94048dd425f17ffd2d0b7c6ce/docs/babylonian/S60_PHASE2_ARCHITECTURE_PLAN.md)
- Computational architecture branch commit `8ec363daa8ed5553c4697586bae9be1462fd3ed2`:
  - [Four-bit algebra definitions and exhaustive result](https://github.com/pirateal/MatrixFlow/blob/8ec363daa8ed5553c4697586bae9be1462fd3ed2/experiments/computational_architecture/PASS4_FOUR_BIT_ALGEBRAS.md)
  - [Global 4D mesh](https://github.com/pirateal/MatrixFlow/blob/8ec363daa8ed5553c4697586bae9be1462fd3ed2/experiments/computational_architecture/PASS13_GLOBAL_4D_MESH.md)
  - [Weighted 4D mesh](https://github.com/pirateal/MatrixFlow/blob/8ec363daa8ed5553c4697586bae9be1462fd3ed2/experiments/computational_architecture/PASS14_WEIGHTED_4D_MESH.md)
  - [Topology/operator separation](https://github.com/pirateal/MatrixFlow/blob/8ec363daa8ed5553c4697586bae9be1462fd3ed2/experiments/computational_architecture/PASS22_TOPOLOGY_OPERATOR_SEPARATION.md)
  - [Packed end-to-end ANF implementation](https://github.com/pirateal/MatrixFlow/blob/8ec363daa8ed5553c4697586bae9be1462fd3ed2/experiments/computational_architecture/fp4_weighted_4d_anf_packed_e2e.cpp)
  - [LLC residency study](https://github.com/pirateal/MatrixFlow/blob/8ec363daa8ed5553c4697586bae9be1462fd3ed2/experiments/computational_architecture/PASS48_LLC_RESIDENCY.md)

These are preserved as provenance references, not copied wholesale into the current programme branch. The current programme branch now contains the semantic registry, recovered contracts and independent qualification tests. Reuse the existing source implementations through their established branch/workflow until a deliberate integration change is tested.
