# Pass 20 — Precomputed 4D connection schedule

## Question

Can we remove coordinate arithmetic from the recurrent inner loop without changing the 4D weighted FP4 computation?

## Method

For every row-major tile, precompute its eight wrapped neighbour tile indices and eight directional GF(16) coefficients. Each iteration then traverses the tile array linearly and consumes this fixed schedule. The bit-plane representation, GF(16) arithmetic, nonlinear S-box, input, iteration count, and output semantics remain unchanged.

The benchmark compares the original row-major kernel with the scheduled kernel in the same process. Both include state-buffer allocation and recurrence. Schedule construction is outside the repeated-use timed region and its memory footprint is reported separately. Exact output equality is checked before timing.

This is a deliberate test of schedule amortization: it is useful only when the same lattice topology and coefficients are reused for multiple recurrent steps or invocations.

## Interpretation

A faster result would show that precomputing connectivity can reduce control/indexing overhead. It would not mean the arithmetic disappeared: every direction still performs the bit-sliced GF(16) multiply and XOR, followed by the nonlinear transform. A slower result means schedule storage/loads cost more than the integer arithmetic they replace.

## Results

Pending GitHub Actions validation and benchmark.
