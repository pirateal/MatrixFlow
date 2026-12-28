# VADD4: SIMD-backed execution inside all three MatrixFlow computers — 2026-12-28

**GitHub Actions run:** [52220468371](https://github.com/pirateal/MatrixFlow/actions/runs/52220468371)  
**Result:** x86-64 benchmark passed, ARM64 benchmark passed, cross-architecture integration smoke test passed. The native JSON reports were parsed and validated in CI.

## What VADD4 does

VADD4 is a batch instruction with five register operands:

VADD4 destination_sum_base, destination_flags_base, source_a_base, source_b_base, length

The registers contain byte addresses and a vector length. In this test, the vector length is 64 bytes:

- source A: memory addresses 0–63;
- source B: memory addresses 64–127;
- packed sums: memory addresses 128–191;
- carry flags: memory addresses 192–255.

Every byte contains two independent four-bit FP4 lanes. For each input byte, the operation performs two separate four-bit additions. Carry does not cross between lanes. The sum byte contains each lane's four-bit result; the flags byte records bit 0 for the low-lane carry and bit 1 for the high-lane carry. Bits 2–7 remain zero.

Each VADD4 instruction processes 64 packed bytes, which represents 128 independent four-bit lane additions.

## Actual execution path

VADD4 runs inside the native C instruction engine. It is not a separate microbenchmark call.

For each of the three computer representations, the implementation:

1. reads the input ranges through that representation's own memory accessor;
2. gathers the packed byte ranges into temporary contiguous buffers;
3. invokes the runtime-selected independent-lane SIMD backend;
4. writes packed sums and carry flags back through that representation's memory accessor.

The three memory access paths remain distinct:

- FP4 uses packed nibble memory.
- Hex-matrix uses the 16×16 hexadecimal address matrix.
- Multidimensional uses its tensor-shaped RAM representation.

The vector arithmetic is dispatched using runtime CPU features, not a CPU model string or a globally compiled ISA requirement.

## Correctness evidence

Both runner jobs performed the common Python reference checks, native C checks, and standalone SIMD kernel tests.

The native engine verifies:

- the original ten-instruction program;
- the not-taken conditional branch;
- all 65,536 possible packed-byte source pairs for scalar ADD4 in each of the three representations;
- the 64-element VADD4 memory-vector workload in each representation, comparing every result byte and every carry-flags byte against the scalar mathematical reference;
- identical final state checksums across the three representations.

The VADD4 state checksum was identical across FP4, hex-matrix and multidimensional on both runners:

11630994a284ebeb

The original program's final state checksum also remained identical:

3f571cd6b94e62b5

The standalone SIMD test independently exhausts all 65,536 source-byte pairs for the lane-wise SIMD operator. The VADD4 integration test then verifies that the SIMD kernel's output is correctly routed through each computer's own memory layout.

## Runner hardware and dispatch

The exact hardware inventory was captured during the same workflow run.

| Property | Ubuntu x86-64 | Ubuntu ARM64 |
|---|---|---|
| Guest-visible CPU | Intel Xeon 6975P-C | Arm Neoverse-N2 |
| Exposed allocation | 2 cores / 4 threads | 4 cores / 4 threads |
| OS image | Ubuntu 26.04 | Ubuntu 24.04 |
| L1 data | 96 KiB across 2 instances | 256 KiB across 4 instances |
| L1 instruction | 128 KiB across 2 instances | 256 KiB across 4 instances |
| L2 | 4 MiB across 2 instances | 4 MiB across 4 instances |
| Shared L3, OS-reported | 480 MiB | 128 MiB |
| VADD4 backend selected | AVX-512 | SVE |

These are guest-visible VM inventory values, not claims of exclusive bare-metal access. CPU model and cache topology can vary between runner allocations.

## Native measurements

The native benchmark used 1,000,000 program/vector iterations and three timed repeats. It reports median rates.

### VADD4 lane-operation throughput

The rates below are logical FP4 lane additions per second. Each VADD4 processes 64 packed bytes, or 128 independent FP4 lane additions. This is not DRAM bandwidth.

| Computer representation | x86-64 AVX-512 | ARM64 SVE |
|---|---:|---:|
| FP4 | 716.1 million lane adds/s | 699.6 million lane adds/s |
| Hex matrix | 836.8 million lane adds/s | 634.3 million lane adds/s |
| Multidimensional | 321.2 million lane adds/s | 370.0 million lane adds/s |

### Original ten-instruction engine throughput

The existing ten-instruction benchmark remains separate from the VADD4 vector workload. Its values should not be interpreted as VADD4 instruction throughput.

| Computer representation | x86-64 instructions/s | ARM64 instructions/s |
|---|---:|---:|
| FP4 | 385.6 million | 310.9 million |
| Hex matrix | 396.3 million | 312.0 million |
| Multidimensional | 305.7 million | 296.4 million |

These measurements come from different virtual runner allocations and are not a controlled vendor-to-vendor comparison. The VADD4 rates include the per-representation gather and scatter work, so differences reflect both memory representation access costs and the selected vector kernel.

## What this establishes — and what it does not

**Established:** one vector arithmetic instruction now runs inside each of the three computer models, through its own memory layout, using runtime-selected hardware vector instructions. Both x86-64 and ARM64 passed the same checks and produced matching per-representation state checksums.

**Not yet established:** this is not a complete general-purpose MatrixFlow processor, a clockless hardware circuit, or a distributed multi-runner execution fabric. VADD4 currently gathers and scatters the vector with scalar memory-access loops around the SIMD arithmetic kernel. The benchmark does not yet fuse adjacent instructions or eliminate intermediate buffers.

The next engineering target is a fused MatrixFlow execution block that combines memory access, FP4 lane arithmetic and subsequent logical operations. We should compare the fused implementation against the current gather → SIMD → scatter path and measure both latency and total memory traffic.

## Artifacts

- [Complete successful workflow](https://github.com/pirateal/MatrixFlow/actions/runs/52220468371)
- [x86-64 native VADD4 report](https://github.com/pirateal/MatrixFlow/actions/runs/52220468371/artifacts/18019204605)
- [ARM64 native VADD4 report](https://github.com/pirateal/MatrixFlow/actions/runs/52220468371/artifacts/18019966919)
- [x86-64 per-run hardware inventory](https://github.com/pirateal/MatrixFlow/actions/runs/52220468371/artifacts/18019379168)
- [ARM64 per-run hardware inventory](https://github.com/pirateal/MatrixFlow/actions/runs/52220468371/artifacts/18020815290)
- [x86-64 runtime CPU feature report](https://github.com/pirateal/MatrixFlow/actions/runs/52220468371/artifacts/18020610559)
- [ARM64 runtime CPU feature report](https://github.com/pirateal/MatrixFlow/actions/runs/52220468371/artifacts/18020002537)
- [x86-64 SIMD correctness report](https://github.com/pirateal/MatrixFlow/actions/runs/52220468371/artifacts/18020640774)
- [ARM64 SIMD correctness report](https://github.com/pirateal/MatrixFlow/actions/runs/52220468371/artifacts/18020501115)

## Next steps

1. Fuse VADD4 with following XOR/compare/select operations so intermediate outputs can remain in the working structure.
2. Compare full-block processing with shorter vectors and variable lengths, preserving scalar fallback.
3. Instrument the gather/scatter path to count bytes read and written per logical lane operation.
4. Build equivalent batch operators for the separate hex-matrix and multidimensional logic operations rather than treating all layouts as simple storage adapters.
5. Once local fused execution is verified on both CPU families, test partitioning a computation across distinct x86 and ARM workers using the same checksummed packet contract.
