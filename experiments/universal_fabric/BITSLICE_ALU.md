# Bit-sliced 8-bit ALU — 2027-01-02

## Architecture

This experiment builds a four-operation, 8-bit ALU over 64 independent lanes.
The two operation-select bit planes choose ADD, XOR, AND, or OR independently
for each lane. Each data bit plane carries one bit from each lane. The ADD path
is a multi-stage carry chain; XOR/AND/OR paths share the same input planes.
The operation masks select the appropriate result planes without unpacking
individual lanes.

Carry-out is defined only for ADD and is zero for the three logical operations.

## Correctness

- Exhaustive coverage: all four operations and all 256 × 256 operand pairs.
- Every exhaustive test is broadcast across all 64 lanes.
- 10,000 randomized mixed-operation batches (640,000 lane cases).
- Benchmark checks the scalar and bit-sliced aggregate results before timing.
- Input generation and scalar unpacking occur outside timed regions.

## Performance interpretation

The scalar baseline uses ordinary uint8_t values and native C arithmetic/
bitwise operations. The bit-sliced path consumes packed bit planes and selects
operations using lane masks. This comparison includes the representation
advantage and cost: it does not include the cost to initially pack source data,
but it does include bit-sliced result reduction. Treat results as a focused
kernel comparison, not end-to-end application performance.

No performance advantage is assumed. Shared GitHub runners are noisy; repeat
on controlled x86 and ARM systems before making throughput claims.
