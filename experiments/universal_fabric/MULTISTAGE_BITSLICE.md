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

## CI result — run 53263095513

Both Ubuntu CPU jobs passed, using Python 3.11 and 3.12 environments.

The multi-stage test passed in both jobs:
- Exhaustive 131,072-case validation.
- 640,000 randomized lane additions.
- Matching aggregate checksum: 66,993,981.

The same benchmark produced different results on the two hosted-runner jobs:
- Python 3.11 job: scalar 16,561 ns, bit-sliced 17,893 ns (0.926×; bit-sliced slower).
- Python 3.12 job: scalar 72,585 ns, bit-sliced 52,826 ns (1.374×; bit-sliced faster).

These are single-run measurements on shared hosted runners, not repeatable performance evidence. The disagreement is itself important: this small circuit does not yet establish a stable speed advantage. Repeat trials on controlled x86 and ARM hosts are needed before drawing performance conclusions.
