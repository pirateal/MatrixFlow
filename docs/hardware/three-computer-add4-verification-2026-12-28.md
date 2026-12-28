# Shared ADD4 instruction across the three MatrixFlow computers — 2026-12-28

**GitHub Actions run:** [52219544909](https://github.com/pirateal/MatrixFlow/actions/runs/52219544909)  
**Result:** both Linux architecture jobs and the cross-architecture integration smoke test passed.

## Instruction definition

The three representations now share an additional instruction:

ADD4 destination_sum, destination_flags, source_a, source_b

The source registers each contain two packed four-bit lanes:
- bits 0–3: low FP4 lane;
- bits 4–7: high FP4 lane.

The instruction adds each lane independently. Carry does not pass from the low lane to the high lane. The destination sum register packs the two four-bit sums modulo 16. The destination flags register contains:
- bit 0: carry out of the low lane;
- bit 1: carry out of the high lane;
- bits 2–7: zero.

This is intentionally different from the existing ADD instruction, which treats both nibbles as the two digits of one base-16 value and propagates low-nibble carry into the high nibble.

## Implementations tested

The same instruction contract is implemented in:
1. FP4 computer: operands and results are read/written through packed nibble storage.
2. Hex-matrix computer: operands and results are read/written through the hexadecimal digit matrix.
3. Multidimensional computer: operands and results are read/written through the multidimensional nibble tensor.

The native C reference engine executes the instruction through each representation's own register accessors and storage layout. The Python reference engine does the same through each computer's corresponding register methods. Both keep the instruction semantics identical.

## Exhaustive correctness

For each of the three computer representations, the test covers all 256 × 256 = 65,536 possible pairs of packed source bytes. It checks both the sum byte and carry-flags byte against the scalar mathematical reference, and confirms bits 2–7 of the flags register remain zero.

The exhaustive sweep is run independently on both x86-64 and ARM64 GitHub runners. The final state of the three representations must match. The native C result reports the same state checksum for all three:

3f571cd6b94e62b5

The Python reference benchmark also reports fp4_lane_exhaustive_pairs: 65536 inside its correctness object.

## Runner fingerprints

| Property | x86-64 runner | ARM64 runner |
|---|---|---|
| CPU | AMD EPYC 7763 | Arm Neoverse-V3 |
| Exposed allocation | 2 cores / 4 threads | 4 cores / 4 threads |
| OS image | Ubuntu 26.04 | Ubuntu 24.04 |
| L1 data | 64 KiB across 2 instances | 256 KiB across 4 instances |
| L2 | 1 MiB across 2 instances | 12 MiB across 4 instances |
| L3 | 32 MiB shared, OS-reported | 96 MiB shared, OS-reported |
| SIMD path selected by the separate batch-kernel tests | AVX2 | SVE (NEON also tested) |

These are guest-visible virtual-machine inventory reports, not claims about exclusive bare-metal processors.

## Native engine baseline (existing ten-instruction benchmark)

The native benchmark still times its original ten-instruction program. The new ADD4 instruction is exhaustively verified by the correctness phase, but is not yet included in the reported instruction-throughput loop. This prevents the new operation from silently changing the meaning of the historic benchmark numbers.

| Representation | x86-64 instructions/s | ARM64 instructions/s |
|---|---:|---:|
| FP4 | 228.5 million | 404.6 million |
| Hex matrix | 258.9 million | 393.6 million |
| Multidimensional | 214.1 million | 380.9 million |

All three produced the same state checksum on each runner. These are preliminary software-engine measurements on different virtual runner allocations, not a controlled CPU-vendor comparison.

## Important measurement boundary

The ADD4 instruction is currently a scalar instruction within the common C reference execution loop. The separate batch FP4 kernel library implements scalar, AVX2, AVX-512, NEON and Linux/AArch64 SVE paths, and benchmarks those paths independently.

Therefore:
- the exhaustive ADD4 tests prove semantic correctness in all three computer representations;
- the SIMD reports prove the packed arithmetic kernels execute correctly and measure their batch throughput;
- they do not yet prove that the interpreter/ISA dispatcher routes a whole ADD4 instruction stream through a SIMD batch kernel.

The next integration step is to add vector/batch instruction forms or a compiler fusion layer, then benchmark end-to-end programs that can amortize setup and output handling.

## Artifacts

- [Complete successful workflow](https://github.com/pirateal/MatrixFlow/actions/runs/52219544909)
- [x86-64 native engine result](https://github.com/pirateal/MatrixFlow/actions/runs/52219544909/artifacts/18020006503)
- [ARM64 native engine result](https://github.com/pirateal/MatrixFlow/actions/runs/52219544909/artifacts/18018159354)
- [x86-64 Python architecture result](https://github.com/pirateal/MatrixFlow/actions/runs/52219544909/artifacts/18020096327)
- [ARM64 Python architecture result](https://github.com/pirateal/MatrixFlow/actions/runs/52219544909/artifacts/18019247507)
- [x86-64 FP4 SIMD correctness report](https://github.com/pirateal/MatrixFlow/actions/runs/52219544909/artifacts/18020006481)
- [ARM64 FP4 SIMD correctness report, including NEON and SVE](https://github.com/pirateal/MatrixFlow/actions/runs/52219544909/artifacts/18018608414)

## Next steps

1. Add an explicitly vectorised/batched ADD4 instruction form, preserving scalar fallback and exact carry semantics.
2. Execute the same vector instruction program through the FP4, hex-matrix and multidimensional memory representations.
3. Measure whole-program throughput and data movement, not just isolated arithmetic kernels.
4. Test mixed-architecture packet exchange after the same instruction vectors and checksums are validated everywhere.
