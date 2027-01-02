# Multi-stage bit-sliced 8-bit adder — 2027-01-02

## Purpose

Move beyond a single full-adder operation. This experiment represents 64
independent 8-bit additions as eight bit planes. Each 64-bit word contains
one bit from each of 64 independent values. Carry propagates across the eight
bit planes as a sequence of Boolean operations.

## Validation

- Exhaustively checks all 256 × 256 × 2 = 131,072 operand/carry combinations.
- Checks 10,000 randomized batches, or 640,000 additional lane additions.
- Before benchmarking, compares the aggregate numeric result from the scalar
  and bit-sliced paths over identical pre-generated inputs.
- The benchmark times only the addition and equivalent output reduction;
  input generation and correctness checking are outside the timed region.

## Interpretation

This tests a small connected multi-stage circuit with inter-stage carry
movement. It is a CPU bit-parallel software implementation, not physical
parallel hardware. A single 64-bit word carries 64 independent lanes, while
the eight bit planes form the serial carry chain.

The benchmark result is hardware/compiler dependent. It is not evidence of
general application speedup, cache residency, or superiority to ordinary
native arithmetic. The next useful extension is a larger circuit with
fan-out and reusable intermediate signals, then x86/ARM comparison.
