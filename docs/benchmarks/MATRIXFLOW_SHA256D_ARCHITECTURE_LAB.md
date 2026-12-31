# MatrixFlow SHA256d Architecture Lab

This experiment compares four execution layouts against OpenSSL SHA256d using the same Bitcoin header template and nonce range:

1. Ripple carry + serial five-input addition + recomputed fixed-header midstate.
2. Parallel-prefix carry + serial five-input addition.
3. Ripple carry + carry-save compressor tree for five-input additions.
4. Parallel-prefix carry + carry-save compressor tree + cached first-block SHA-256 midstate.
5. Ripple carry + cached midstate alone, to isolate fixed-work elimination.
6. Four-bit block carry-lookahead, with and without carry-save, to test a compromise between ripple and full prefix.

Each implementation is checked byte-for-byte against OpenSSL for every nonce, and the Bitcoin genesis known-answer vector is checked. Three timed repetitions are reported using the median. Workload: 16,384 nonce candidates on x86-64 and ARM64.

The parallel-prefix adder uses five doubling-distance prefix stages over 32 bit positions. The carry-save implementation compresses five operands into two before the final carry-propagate addition. The cached midstate removes the fixed first 64-byte header block from repeated batches.

Important: this is an architecture experiment, not a claim of mining competitiveness. Prefix logic may reduce Boolean dependency depth while increasing instruction count; the compressor tree may help or hurt depending on compiler scheduling and CPU SIMD capabilities. Compare both latency and throughput, and retain negative results.


## Implementation debugging notes

The first CI compile caught an incorrect C++ type declaration in the prefix network. The next exactness run caught that the prefix group-propagate array had replaced the original per-bit propagate values needed to form sum bits. Both defects were corrected before accepting performance measurements. The benchmark also consumes output bytes through a volatile sink to prevent dead-code elimination.

The expanded tournament isolates midstate reuse and compares a 4-bit block carry-lookahead adder. The block method calculates a group generate/propagate summary for each four-bit segment, while retaining local within-group carry logic. This may provide a better software trade-off than a full 32-bit prefix network.

## Verified tournament results

GitHub Actions run [#52954955060](https://github.com/pirateal/MatrixFlow/actions/runs/52954955060) passed on Ubuntu x86-64 and ARM64. Each variant was checked against OpenSSL for all 16,384 nonce values; the genesis known-answer vector passed. Timings are medians of three runs.

| Variant | x86-64 hashes/s | ARM64 hashes/s |
|---|---:|---:|
| Ripple + serial + recompute midstate | 266,763 | 310,795 |
| Ripple + serial + cached midstate | 339,115 | 436,376 |
| 4-bit block carry-lookahead + cached midstate | 336,877 | 417,252 |
| Full parallel-prefix + cached midstate | 177,538 | 228,040 |
| Ripple + carry-save + cached midstate | 337,032 | 446,122 |
| 4-bit block carry-lookahead + carry-save + cached midstate | 334,540 | 435,163 |
| Full prefix + carry-save + cached midstate | 236,666 | 309,971 |

OpenSSL measured 1,327,661 hashes/s on x86-64 and 1,127,047 hashes/s on ARM64 in this run.

### What the results say

- **Midstate reuse is the clear win so far:** 1.27x on x86-64 and 1.40x on ARM64 compared with recomputing the fixed first block. This is work elimination, not a faster adder.
- **Full parallel-prefix carry is a loss in this software representation:** around 48% slower than ripple with midstate on both architectures. Its extra Boolean operations and temporary arrays outweigh its shorter logical depth.
- **Four-bit block carry-lookahead is approximately neutral to slightly slower** than ripple. It does not justify its additional complexity yet.
- **Carry-save is approximately neutral on x86-64** and showed a small ~2% improvement on ARM64 in this run. That difference is too small to treat as established without more repetitions and longer timed windows.
- Even with midstate reuse, OpenSSL remains about 3.9x faster on x86-64 and 2.6x faster on ARM64. This is not yet an accelerated SHA256d implementation.

The best next optimisation target is not a more elaborate adder. It is to improve the bit-plane SHA execution itself: reduce per-batch packing/unpacking, precompute invariant schedule components where mathematically possible, test wider batches, and compile with architecture-native vectorisation. A fair follow-up should measure generic versus `-march=native` builds, longer workloads, and repeated trials.


The generic-versus-native compiler comparison was added after the first tournament. The next run increases the sample to 131,072 nonce candidates per build to reduce timer noise in the short native runs.
