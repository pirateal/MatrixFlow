# MatrixFlow Three-Architecture Lab

This experiment compares three representations of one small, general-purpose computer:

1. **FP4:** packed 4-bit cells, two cells per byte, with nibble-level carry.
2. **Hex matrix:** a 4x4 register digit matrix and a 16x16 address matrix, with hexadecimal-cell carry.
3. **Multidimensional:** a 2x2x4 register tensor and a 2x16x16 RAM tensor, with carry propagation between nibble planes.

All three run the same instruction stream and share the same architectural contract: eight 8-bit registers, 256 byte-addressable memory locations, LOAD/STORE, immediate loads, ADD (base-16 carry propagation), ADD4 (two independent FP4 lanes with separate carry flags), VADD4 (batch independent FP4-lane arithmetic over a memory range, routed through the runtime-selected SIMD backend), XOR, compare, conditional branch and HALT.

## What is tested

- Identical register and memory outcomes across all three representations.
- Exhaustive validation of all 65,536 input byte pairs for the ADD4 instruction on all three representations, including independent carry flags.
- VADD4 batch execution over a 64-byte memory vector on all three representations; SIMD backend outputs are checked against the independent scalar result.
- Both taken and not-taken conditional branches.
- A canonical checksummed binary packet transferred FP4 -> hex -> multidimensional -> FP4.
- Median instruction throughput over repeated runs.
- Estimated Python object footprint of each representation.
- Runner OS, CPU identity, Python version and logical CPU count.

## Important measurement boundary

This first benchmark is a **software representation and execution experiment**. It measures the Python reference engines and their data structures on the physical GitHub runner CPUs. It does not claim that Python objects are physical FPGA gates, that cache residency is guaranteed, or that these three data layouts are yet optimized native code. The next stage should add compiled C implementations and cache-working-set measurements while preserving the same instruction and packet contracts.

The Python object-footprint estimate includes interpreter object overhead and is not a packed hardware bit count. Compare it as a software working-set indicator, not as a direct silicon-area estimate.

## Run locally

```bash
python experiments/three_architecture/benchmark.py --iterations 12000 --repeats 3
```

## Native C stage

`native_benchmark.c` implements the same eight-register, 256-byte-memory ISA in portable C11 for all three representations. In addition to the original instruction stream and both branch paths, the verifier exhaustively checks all 65,536 packed-byte input pairs for ADD4. ADD4 writes its packed two-lane result to one destination register and the separate carry flags (bit 0 low lane, bit 1 high lane) to a second destination register. All three representations must produce identical state and checksums before timing. The GitHub workflow compiles with `-O3 -std=c11 -Wall -Wextra -Werror` and records three-run median throughput as a separate JSON artifact. These are native software-engine measurements, not evidence of a physical asynchronous or clockless circuit. The interpreter dispatch remains common across representations, so the first comparison isolates representation access/storage costs under one shared execution loop.

## GitHub Actions

The workflow runs on Ubuntu, Windows and macOS GitHub-hosted runners, uploads one JSON result per platform, and runs an integration smoke test after all three benchmark jobs pass.


## Memory-layout correction

The FP4 C RAM backing store is 256 bytes (512 nibbles), matching the 256-byte architectural memory. Earlier native builds used a 128-byte backing array, which was too small for the upper half of the address space. Do not use throughput results from builds before this correction.
