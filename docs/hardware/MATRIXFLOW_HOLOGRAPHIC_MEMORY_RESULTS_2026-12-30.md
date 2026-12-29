# MatrixFlow Holographic Matrix Memory — runner results

**Date:** 2026-12-30 (Australia/Sydney)  
**Branch:** `matrixflow-holographic-memory-lab-v1`  
**Workflow:** [MatrixFlow Holographic Matrix Memory Lab](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-holographic-memory-lab.yml)  
**Initial run:** [52551035052 — all jobs successful](https://github.com/pirateal/MatrixFlow/actions/runs/52551035052)  
**Repeat run:** [52551255668 — all jobs successful](https://github.com/pirateal/MatrixFlow/actions/runs/52551255668)

## Result

Both runs passed all three jobs:

- Ubuntu x86-64 memory benchmark and RTL simulation.
- Ubuntu ARM64 memory benchmark and RTL simulation.
- Cross-architecture logical checksum and recall-accounting comparison.

The repeat run also verified the updated runner-inventory reporting and recorded the guest-visible CPU/cache topology below. Both native jobs compiled the C experiment with `-O3 -std=c11 -Wall -Wextra -Werror`, recovered every compressed page, validated the report, and simulated the SystemVerilog read head with Icarus Verilog.

## Hardware acquired in the repeat run

| Property | Ubuntu x86-64 | Ubuntu ARM64 |
|---|---|---|
| Guest-visible CPU | AMD EPYC 9V74 80-Core Processor | Arm Neoverse-V3 |
| CPUs exposed to job | 4 logical | 4 logical |
| L1 data | 32 KiB | 64 KiB |
| L1 instruction | 32 KiB | 64 KiB |
| L2 unified | 1 MiB | 3 MiB |
| L3 unified | 32 MiB | 96 MiB |
| Coherency line | 64 bytes | 64 bytes |

These are the cache values exposed to the hosted VM on these particular allocations. They are not fixed properties of a runner label and do not imply exclusive ownership or reservation of physical host cache.

## Architecture under test

- 4D logical address space: (8^4 = 4,096) cells.
- Associative trace: 12 value-bit planes × 4,096 features × 16 bits = **98,304 bytes**.
- Payload page: 4 KiB, stored as two exact compressed datasets.
- At 512 records, each dataset represents 2 MiB of original page data; the metadata directory occupies 16 KiB.
- The read head uses LUT2 descriptor `0x9` (XNOR/equality) for tag comparisons across eight ways. It is combinational and contains no clock input.

## Exact payload and recall results

At 16, 64 and 256 records, all queried keys produced direct associative candidates. At 512 records, both architectures and both runs returned:

| Measurement | x86-64 | ARM64 |
|---|---:|---:|
| Direct associative candidates | 498 / 512 | 498 / 512 |
| Exact fallback lookups | 14 / 512 | 14 / 512 |
| Failed lookups | 0 | 0 |
| Exact page reads with CRC verification | 512 / 512 | 512 / 512 |
| Structured-data compression | 26.7467:1 | 26.7467:1 |
| High-entropy-data compression | 0.9973:1 | 0.9973:1 |

The cross-architecture validator confirmed identical logical checksums, candidate-hit counts, fallback counts, failure counts and exact-read counts. The compressed-page round trips were lossless in both runs.

Compression is content-dependent. The structured page generator deliberately repeats small patterns and compresses well. The deterministic high-entropy pages do not compress and show a small zlib size overhead. These ratios are properties of these synthetic test inputs, not general MatrixFlow compression guarantees.

## Read-head software performance

Average lookup time at 512 records, measured in the repeat run:

| CPU architecture | Associative trace correlation | Exact linear tag scan |
|---|---:|---:|
| x86-64 | 15.44–15.63 µs | 0.288–0.292 µs |
| ARM64 | 18.06 µs | 0.225–0.231 µs |

The current software correlation path is roughly **53–54× slower** than a linear tag scan on the tested x86-64 allocation and **78–80× slower** on the tested ARM64 allocation. This is a correctness and associative-recall demonstration, not a speed win. The current implementation recomputes a 4,096-feature codeword and correlates every trace plane serially. It should next be bit-sliced/vectorized, blocked, or mapped into a genuinely parallel hardware read head. The baseline must remain available until measurements prove an improvement.

## RTL validation

Icarus Verilog reported:

```text
PASS: all 16 LUT2 functions; empty, exact and duplicate-tag read-head cases
```

This verifies the combinational RTL simulation. It does not constitute FPGA synthesis, placement, routing, timing closure, a bitstream, or a physical hardware test.

## Interpretation and limits

1. The 4D space is a logical address map. It does not manufacture physical memory capacity; only stored pages, metadata and the trace consume physical bytes.
2. The associative trace is a lossy index with possible cross-talk. Exact tags plus a fallback scan protect payload correctness.
3. The host processor manages its own cache. The 96 KiB trace may benefit from cache locality, but this test did not reserve cache or prove residency. Cache is volatile and not persistent backing storage.
4. “Holographic” refers to distributed, superimposed associative encoding. This is not optical holography.
5. The payload compression stage uses ordinary lossless zlib. Future MatrixFlow-native FP4/Tucker quantization experiments must report reconstruction error separately and must not be called lossless unless byte-exact recovery is demonstrated.

## Next engineering targets

- Replace the serial codeword generation and correlation with packed bit planes and SIMD.
- Sweep trace size, code dimension, value precision and record load; plot recall and fallback rate.
- Compare the associative trace against hash tables and linear lookup across larger record counts.
- Add a bounded hot-page cache and measure hit rate, eviction and refetch behavior.
- Synthesize the read-head RTL with Yosys and report gate/LUT estimates separately from CPU benchmark numbers.
