# Cache-expansion and FP4 logic experiment (v2)

This experiment tests a software-managed cache hierarchy strategy without claiming to enlarge or reserve physical CPU caches.

## Idea

Each byte stores two independent FP4 lanes. A two-input, four-bit truth-table descriptor is applied independently to each nibble. Three gates form a composable circuit pipeline:

1. `LUT2(A, B, 0x6)` — XOR
2. `LUT2(stage1, C, 0x9)` — equivalence / XNOR
3. `LUT2(stage2, B, 0xE)` — OR

The baseline writes each intermediate array as a separate full-working-set pass. The tiled version fuses all three stages inside a bounded tile, retaining intermediates in registers and reducing full-array traffic. Tile sizes are swept from 4 KiB to 4 MiB while working sets grow from 256 KiB to 64 MiB.

## Correctness

Before timing, all 16 possible 2-input Boolean truth tables are compared exhaustively between a scalar reference and the packed two-FP4-lane implementation for all 65,536 byte input pairs. Every tiled pipeline output is compared byte-for-byte and by checksum with the flat baseline.

## Interpretation

- This is a *software cache-working-set and data-reuse experiment*, not a physical cache expansion or cache reservation.
- Cache topology is recorded by the workflow; tile sizes are swept rather than assumed to fit a particular cache.
- The benchmark reports guest-visible throughput and timing. VM placement, scheduling, frequency scaling and host contention can affect results.
- A faster tile is useful only if the result repeats on fresh x86-64 and ARM64 allocations.

## Run locally

```sh
cc -O3 -std=c11 -Wall -Wextra -Werror experiments/cache_expansion/fp4_cache_expansion.c -o fp4-cache-expansion
./fp4-cache-expansion > results.jsonl
```

## Three-way control

The benchmark includes a **blocked but non-fused** control: it processes one tile at a time, but still writes and rereads the two intermediate arrays inside that tile. This distinguishes gains from cache blocking alone from gains due to eliminating intermediate-array traffic through fusion.

## Composed FP4 arithmetic check

A 4-bit ripple-carry adder is now built from the same 2-input truth-table gates (XOR, AND and OR). The test exhaustively checks every pair of packed input bytes, which covers 65,536 combinations and two independent FP4 adders per byte. Carry-out is intentionally discarded to match modulo-16 FP4 addition.

## Randomized timing and topology-guided candidate

The three strategies are now warmed and then measured in randomized order for seven rounds per tile. The reported time is the median of those seven measurements. This reduces systematic order bias, though it does not remove VM scheduling or frequency noise.

A separate policy script reads the guest-visible L2 cache size from sysfs and selects the swept tile nearest to one quarter of that L2 instance. It reports the measured result for that candidate while retaining the complete tile sweep as the control. This is an experimental heuristic, not an assumed universal optimum.

## Cross-allocation repeatability

The workflow now launches three fresh x86-64 allocations and three fresh ARM64 allocations. Each allocation runs the seven-round randomized sweep independently and uploads its own hardware inventory, raw measurements and topology-policy report. Compare medians and spread across allocations before promoting a tile policy.

## Four-operation FP4 ALU

The same LUT primitives now compose a four-operation FP4 ALU: modulo-16 addition, XOR, AND and OR. Each byte carries two independent FP4 lanes. The ALU is exhaustively checked for all 65,536 packed input pairs per operation (262,144 operation/input-pair checks total).

A separate throughput comparison measures the LUT-composed implementation against a direct native-integer reference at 256 KiB, 4 MiB and 16 MiB working sets. Each operation/size pair uses seven randomized-order repetitions. This is a software implementation cost comparison, not a claim that a physical gate fabric should be slower or faster than native CPU arithmetic.

The ALU benchmark emits 12 additional records (four operations across three working-set sizes) per runner allocation. The validator requires all 12 records and verifies their randomized seven-repetition metadata and positive timing values.

## LUT2 descriptor compilation and carry-lookahead adder

The generic four-minterm LUT2 implementation has been replaced by a 16-entry truth-table compiler. Each descriptor maps to a minimal two-input Boolean expression (including constants, wires, inversion, XOR/XNOR, AND/NAND and OR/NOR forms). The byte-wide operation naturally applies to both FP4 nibbles in parallel. The exhaustive 16-function test remains the correctness guard.

The composed FP4 adder now uses packed XOR and AND LUT outputs to form propagate and generate vectors, then combines carries with a short packed carry-lookahead network. A nibble-boundary mask prevents carry leakage between the two FP4 lanes. This replaces the earlier serial per-bit ripple implementation.

## FP4 2:1 multiplexer

A two-source, four-bit multiplexer is now composed from the same LUT2 AND and OR descriptors. The low and high FP4 lanes have independent selector bits. Exhaustive validation covers all 256 × 256 packed data-byte pairs and all four selector combinations (262,144 cases) per runner allocation.

## FP4 comparison and conditional control circuit

The fabric now includes an unsigned 4-bit comparator operating independently on both packed FP4 lanes. It emits per-lane less-than/equal/greater-than flags and a selector bit. The selector drives the existing LUT-composed 2:1 mux.

A three-stage example composes the existing modulo-16 ADD4, the comparator, and the mux: calculate A+B, then select the sum when A<B or B otherwise. The validator exhaustively checks all 65,536 packed input-byte pairs (two independent FP4 lanes) against a scalar reference. These are logical/software circuit semantics; they do not imply physical FPGA hardware.

## ARM64 ADD4 implementation comparison

A separate packed-arithmetic candidate computes the low and high FP4 lanes with independent masked byte additions. It is compared with the existing LUT-composed carry network at 256 KiB, 4 MiB and 16 MiB. Each size uses seven randomized-order repetitions, checks byte-for-byte equality and checksum equality, and reports candidate speedup. The candidate remains a benchmark-only alternative until cross-allocation x86-64 and ARM64 results justify a backend decision.

## Two-lane configurable FP4 ALU

A two-level 4:1 mux tree now selects among ADD4, XOR4, AND4 and OR4. Each packed FP4 lane receives its own independent 2-bit opcode (0=ADD4, 1=XOR4, 2=AND4, 3=OR4). The exhaustive validator checks all 16 low/high opcode combinations across all 65,536 packed input-byte pairs: **1,048,576 cases per runner allocation**. This is a combinational configurable datapath; it does not add a clocked register bank.
