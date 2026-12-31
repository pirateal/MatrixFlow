# Weighted 4D Lattice — Source and Mathematical Audit

**Status:** repository-backed source audit; independent cross-architecture qualification remains in progress.  
**Source branch:** `mf-computational-architecture`  
**Pinned source commit:** `8ec363daa8ed5553c4697586bae9be1462fd3ed2`  
**Programme branch:** `matrixflow-multi-architecture-kernel-v1`

## 1. Source dependency chain recovered

The historical Pass45 end-to-end executable is not a standalone kernel. Its include chain is:

1. `fp4_weighted_4d_anf_packed_e2e.cpp` (Pass45): benchmark orchestration, AVX2 pack, SWAR unpack, exact comparisons and timing.
2. `fp4_weighted_4d_avx2.cpp` (Pass16): byte-per-node AVX2 reference and AVX2 feature detection.
3. `fp4_weighted_4d_mesh.cpp` (Pass14): mathematical definition, scalar oracle, bit-sliced implementation, tile topology, GF(16) arithmetic, S-box, and later optimized variants.
4. `fp4_transpose_cache_benchmark.cpp` (Pass36): AVX2 packing and SWAR unpacking primitives; includes Pass35 shared conversion/benchmark definitions.

This dependency chain matters: Pass45 is the integrated measurement harness, Pass14 is the core mathematical implementation, and Pass16 is an optimized byte-domain comparison. Do not cite Pass45 alone as the architecture specification.

## 2. Native state and topology

Each tile contains 64 nodes in a fixed local shape:

`2 × 2 × 4 × 4 = 64`.

Four 64-bit words encode the four GF(16) coordinate bit planes. Bit position is the local node index:

`index = a*32 + b*16 + c*4 + d`.

The global lattice is a four-dimensional periodic torus. For `side = s`, tile coordinates are in `Z_s^4`; the global node extents are `(2s, 2s, 4s, 4s)`. Each node has eight orthogonal neighbours: the positive and negative direction on each of four axes. Periodic wrap applies independently on all axes.

The topology is distinct from the coefficient field. The neighbour map is determined by tile coordinates, local coordinates and periodic boundary rules. The directional coefficient is determined by tile coordinates and direction.

## 3. Algebra and update equation

The node alphabet is the finite field GF(16), not integer arithmetic modulo 16 and not IEEE floating-point FP4.

The source uses polynomial-basis multiplication modulo:

`p(x) = x^4 + x + 1` (binary polynomial `0x13`).

For a tile coordinate `t=(a,b,c,d)` and direction `r∈{0,…,7}`, the deterministic coefficient is:

`w(t,r) = 1 + ((3a + 5b + 7c + 11d + 2r) mod 15)`.

For node `v` in tile `t`, the source recurrence is:

`u(v) = state(v) XOR input(v) XOR XOR_r [ w(t,r) *GF16 state(neighbour_r(v)) ]`

`next(v) = S(u(v))`.

The sum is field addition, which is bitwise XOR in this polynomial basis. The coefficient values are deterministic heterogeneous test coefficients; the source does not establish that they are learned or trained model weights.

## 4. Nonlinear transform

The scalar S-box computes multiplicative inverse in GF(16), maps zero to zero before the affine transform, and applies the four-bit affine map implemented by rotate/XOR with constant 9. The bit-sliced implementation computes the same map using polynomial-basis field operations and bit-plane complements.

Pass44 introduces a direct algebraic-normal-form (ANF) Boolean network. Pass46 factors shared XOR expressions while preserving the ten nonlinear monomials. These are implementation forms of the same 16-entry substitution function, not new algebras or different architectures.

**Required next proof artifact:** exhaustively enumerate all 16 inputs and compare (a) scalar S-box, (b) field-inverse bit-sliced S-box, (c) direct ANF and (d) shared ANF. Then test the full 4D recurrence against an independent oracle on tiny torus sizes and targeted boundary cases. Existing historical differential tests are useful evidence, but the programme should own a small independently implemented reference test rather than relying only on the historical translation unit.

## 5. Coefficient-table reduction

Pass47 reduces coefficient lookup to a 15×8 table (120 bytes). This is exact because the coefficient formula depends on tile coordinates only through the residue:

`q = (3a + 5b + 7c + 11d) mod 15`.

Then `w(t,r)=1+((q+2r) mod 15)`. The reduction changes coefficient lookup representation only; it does not change topology or update semantics. The original formula-driven path remains a valuable differential reference.

## 6. Packing and benchmark boundaries

Pass45 compares:
- scalar byte-per-node oracle;
- explicit AVX2 byte-per-node implementation;
- resident Pass14 bit-sliced recurrence;
- resident ANF bit-sliced recurrence;
- complete AVX2-pack / ANF-compute / SWAR-unpack path.

The end-to-end path includes conversion in its timing and checks the decoded output against the scalar oracle. The resident bit-sliced measurements exclude input packing. Keep these measurement categories separate.

Historical Pass45 records report exact output equality and roughly 11–12× AVX2-byte versus packed end-to-end ratios on the cited hosted Linux/Windows runs. Those values are workload-, compiler-, and runner-specific historical observations, not portable performance guarantees. They do not establish an advantage over every optimized implementation, nor do they prove physical cache residency. The architectural acceptance criterion is semantic correctness and composability, not a speed ratio.

## 7. Implementation audit findings and risks

- **Representation clarity:** the 64-node tile is a layout for bit-sliced parallel evaluation; the mathematical state is 64 GF(16) symbols, not one 256-bit scalar.
- **Boundary correctness:** bit-plane shifts exchange edge bits with the corresponding neighbouring tile. The scalar oracle instead resolves global coordinates. This is a useful independent implementation strategy.
- **Coefficient exactness:** the residue table is mathematically equivalent to the coordinate formula; preserve the formula path as a test oracle.
- **S-box exactness:** direct and shared ANF are Boolean circuits for the existing S-box. Exhaustive 16-input qualification is cheap and should be part of the programme's portable tests.
- **SIMD portability:** Pass16/Pass45 require AVX2 and are not ARM64-native paths. The four-plane recurrence itself uses 64-bit integer operations and should be portable to ARM64; the packing front-end needs a portable scalar/NEON alternative if measured end-to-end portability is desired.
- **Concurrency:** current source uses whole-lattice ping-pong state buffers per iteration. Parallel tile execution is possible because each output tile reads only the immutable current buffer and writes a disjoint next tile. The implementation must keep coefficient/topology data immutable during a step and provide a barrier between iterations.
- **Small torus aliasing:** side=2 is valid for the existing test harness but positive and negative neighbours on a given tile axis refer to the same other tile at tile granularity. Tests must also exercise larger side values and local edge wrapping; the independent oracle should explicitly cover both.
- **Semantics boundary:** this is a discrete synchronous cellular/lattice recurrence. It is not evidence of asynchronous transistor-level execution, a physical optical system, or CCA/pre-Neumann semantics.

## 8. Next engineering sequence

1. Add a programme-owned portable GF(16) and S-box semantic test with exhaustive 16×16 multiplication and all 16 S-box inputs.
2. Add a tiny independent 4D scalar oracle using global coordinates, and compare all four bit-sliced S-box variants on seeded states and boundary-heavy cases.
3. Add a portable C++ kernel target without AVX2-only packing assumptions; run on Ubuntu x86-64 and ARM64.
4. Define a narrow kernel contract: state domain, tile shape, topology, coefficient policy, step semantics, serialization, and deterministic seed/input rules.
5. Add a safe tile-parallel execution experiment with a per-step barrier; preserve a serial oracle.
6. Only after those gates, create an adapter to the shared MatrixFlow execution/network layer. Do not merge the historical source branch wholesale and do not claim this lattice is CCA.

## Source links

- [Pass14 core weighted 4D implementation](https://github.com/pirateal/MatrixFlow/blob/8ec363daa8ed5553c4697586bae9be1462fd3ed2/experiments/computational_architecture/fp4_weighted_4d_mesh.cpp)
- [Pass16 AVX2 byte reference](https://github.com/pirateal/MatrixFlow/blob/8ec363daa8ed5553c4697586bae9be1462fd3ed2/experiments/computational_architecture/fp4_weighted_4d_avx2.cpp)
- [Pass45 packed end-to-end harness](https://github.com/pirateal/MatrixFlow/blob/8ec363daa8ed5553c4697586bae9be1462fd3ed2/experiments/computational_architecture/fp4_weighted_4d_anf_packed_e2e.cpp)
- [Pass45 benchmark record](https://github.com/pirateal/MatrixFlow/blob/8ec363daa8ed5553c4697586bae9be1462fd3ed2/experiments/computational_architecture/PASS45_ANF_PACKED_END_TO_END.md)
- [Pass14 architecture record](https://github.com/pirateal/MatrixFlow/blob/8ec363daa8ed5553c4697586bae9be1462fd2/experiments/computational_architecture/PASS14_WEIGHTED_4D_MESH.md)


## 9. Programme-owned independent reference added

The programme now has a second implementation in `experiments/computational_architecture/weighted_4d_reference.py`. Unlike the historical bit-sliced code, it stores a flat array in global coordinate order and resolves each of the eight neighbours by explicit modulo wrapping over the four global dimensions. It uses a separately written GF(16) scalar multiplication table and direct scalar S-box.

Its tests include:
- a deterministic side-2, two-step golden output digest;
- zero-iteration identity;
- field-table range and scalar consistency;
- rejection of invalid dimensions and symbols.

This oracle is intended as a stable cross-implementation contract for the next portable C++ kernel and later bit-sliced differential tests. It does not yet constitute a direct differential comparison against the historical C++ executable in CI; that is the next integration gate.

## 10. Exhaustive S-box qualification correction

During source-to-test review, an initial programme test draft contained an incorrect transcription of Pass46's shared-subexpression ANF equations. The equations were re-read directly from the pinned historical source and corrected to match the exact five shared intermediates and four output expressions. The corrected shared ANF and direct ANF were then evaluated against the scalar inverse-based S-box for all 16 inputs; all outputs match.

This is recorded explicitly because independent test code must not be treated as an oracle merely because it is separately written. The source transcription itself required review.


## 11. Portable C++ scalar kernel added

Added `experiments/computational_architecture/weighted_4d_portable.cpp`, a C++17 implementation that uses a flat global-coordinate state array, explicit modulo neighbour resolution, the GF(16) polynomial multiplication table and scalar inverse-based S-box. It has no AVX2 or architecture-specific intrinsics.

A deterministic side-2, two-step fixture is locked to FNV-1a `ace7a9de38afceac` (1,024 nodes). The same fixture's Python reference has SHA-256 `e655d17e4b3afa6fe6fe75ee229301306f254667a3339c5610330f13eae87bb3`. The portable kernel checks its FNV-1a value and exits nonzero on mismatch.

The x86-64/ARM64 semantic workflow now includes a strict C++17 compile (`-Wall -Wextra -Werror`) and executes the portable kernel. The source is committed, but the newest workflow result still needs to be observed before describing cross-runner C++ execution as passed.


## 12. Differential qualification against pinned historical kernels

A CI harness now checks out the historical Pass14 source at
`8ec363daa8ed5553c4697586bae9be1462fd3ed2` and compares its implementations
directly with the programme-owned portable C++ kernel. It converts the
independent global-coordinate fixture into the historical tile representation,
then compares every output GF(16) symbol.

The harness compares three historical paths:
- Pass14 scalar global-coordinate tile oracle;
- Pass14 bit-sliced implementation;
- Pass46 shared-ANF / Pass47 coefficient-table bit-sliced implementation.

The differential is run for two synchronous iterations at both side 2 and side
3. Side 2 preserves the historical small-torus case where opposite directions
can share a neighbouring tile address; side 3 exercises distinct positive and
negative tile neighbours. Each case passed exactly on both Ubuntu x86-64 and
Ubuntu ARM64 in run
[52933001731](https://github.com/pirateal/MatrixFlow/actions/runs/52933001731).
The run output recorded all three historical paths as PASS for both sizes on
both architectures.

## 13. Deterministic parallel execution

The portable C++ implementation now has a parallel step implementation. It
partitions the flat output-node range into disjoint contiguous worker ranges.
Every worker reads the same immutable current-state and input buffers and
writes only its assigned output range. Joining all workers is the generation
barrier; the next iteration starts only after all writes are complete.

The CI fixture executes the two-step side-2 workload in serial and with four
workers, then checks exact vector equality and the existing FNV-1a golden
checksum. Both x86-64 and ARM64 passed this comparison in run
[52932691959](https://github.com/pirateal/MatrixFlow/actions/runs/52932691959);
the job log records
`serial_parallel_equal=true` and
`fnv1a=ace7a9de38afceac`.

This is a first correctness implementation, not yet a performance claim or a
complete persistent worker scheduler. It uses a thread join barrier per
iteration; a reusable thread pool and tile-level scheduling can be evaluated
later without changing the recurrence contract.
