# MatrixFlow Holographic Matrix Memory — runner results

**Date:** 2026-12-30 (Australia/Sydney)  
**Branch:** `matrixflow-holographic-memory-lab-v1`  
**Workflow:** [MatrixFlow Holographic Matrix Memory Lab](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-holographic-memory-lab.yml)  
**Run:** [52551035052 — all jobs successful](https://github.com/pirateal/MatrixFlow/actions/runs/52551035052)  
**Commit tested:** `aa7e7752e9cbfe4c2e9ef0792010b6405ea0a389`

## Result

All three jobs passed:

- Ubuntu x86-64 memory benchmark and RTL simulation.
- Ubuntu ARM64 memory benchmark and RTL simulation.
- Cross-architecture logical checksum and recall-accounting comparison.

Both native runner jobs compiled the C experiment with `-O3 -std=c11 -Wall -Wextra -Werror`, recovered every compressed page, validated the report, and simulated the SystemVerilog read head with Icarus Verilog.

## Architecture under test

- 4D logical address space: (8^4 = 4,096) cells.
- Associative trace: 12 value-bit planes × 4,096 features × 16 bits = **98,304 bytes**.
- Payload page: 4 KiB, stored as two exact compressed datasets.
- At 512 records, each dataset represents 2 MiB of original page data; the metadata directory occupies 16 KiB.
- The read head uses LUT2 descriptor `0x9` (XNOR/equality) for tag-bit comparisons across eight ways. It is combinational and contains no clock input.

## Exact payload and recall results

At 16, 64 and 256 records, all queried keys produced direct associative candidates. At 512 records:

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

Average lookup time at 512 records, measured by the C benchmark:

| CPU architecture | Associative trace correlation | Exact linear tag scan |
|---|---:|---:|
| x86-64 | 12.26–12.43 µs | 0.261–0.262 µs |
| ARM64 | 20.14–20.16 µs | 0.290–0.292 µs |

The software correlation path is about 47× slower than the linear scan on the tested x86-64 runner and about 69× slower on ARM64. This is a correctness and associative-recall demonstration, not a speed win. The current implementation recomputes a 4,096-feature codeword and correlates every trace plane serially. It should next be bit-sliced/vectorized, blocked, or mapped into a genuinely parallel hardware read head. The baseline must remain available until measurements prove an improvement.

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
