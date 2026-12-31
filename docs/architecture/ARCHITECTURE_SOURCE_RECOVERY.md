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

