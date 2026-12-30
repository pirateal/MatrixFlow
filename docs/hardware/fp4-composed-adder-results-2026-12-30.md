# FP4 composable logic validation — 2026-12-30

**Workflow:** [run 52752455786](https://github.com/pirateal/MatrixFlow/actions/runs/52752455786)  
**Branch:** `matrixflow-cache-expansion-fp4-fabric-v2`  
**Commit:** `ab0ea73f79ec97978ed3b93099b4e712cefcd270`  
**Result:** x86-64 and ARM64 passed.

## What was added

The fabric now composes the 2-input LUT primitive into a 4-bit ripple-carry adder. Each bit uses the same programmable truth-table primitive:

- Propagate: XOR(`0x6`)
- Sum: XOR(propagate, carry)
- Generate: AND(`0x8`)
- Carry propagation: AND(propagate, carry)
- Carry merge: OR(`0xE`)

Two independent FP4 values are processed per byte. Carry-out is discarded to match modulo-16 addition.

## Exhaustive validation

The test enumerates every pair of 8-bit packed inputs (256 × 256 = 65,536 pairs). Each input byte contains two FP4 values, so this exhaustively covers two independent 4-bit additions per pair. The LUT-composed circuit is compared against the ordinary modulo-16 addition reference.

Both architecture jobs emitted:

- `status: PASS`
- `truth_tables: 16`
- `input_pairs: 65,536`
- `composed_adder_pairs: 65,536`
- All flat, blocked and fused pipeline output/checksum validations passed.

This establishes functional composability of the FP4 truth-table gates into a small arithmetic circuit. It does **not** yet establish that the gate-composed adder is faster than native integer arithmetic; that should be a separate benchmark with gate count, latency, throughput and cache-resident scaling reported independently.

## Evidence

- [Successful x86-64 + ARM64 workflow](https://github.com/pirateal/MatrixFlow/actions/runs/52752455786)
- [Experiment source](https://github.com/pirateal/MatrixFlow/blob/matrixflow-cache-expansion-fp4-fabric-v2/experiments/cache_expansion/fp4_cache_expansion.c)
- [Experiment README](https://github.com/pirateal/MatrixFlow/blob/matrixflow-cache-expansion-fp4-fabric-v2/experiments/cache_expansion/README.md)
