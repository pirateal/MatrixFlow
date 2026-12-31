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
