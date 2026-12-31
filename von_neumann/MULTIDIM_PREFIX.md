# 32-bit and 64-bit multidimensional prefix architecture

## Architecture

`matrixflow_multidim_prefix_adder` is parameterized by width and divides operands into 4-bit local arithmetic lanes. Each lane computes a group-propagate (P) and group-generate (G) summary. A staged parallel-prefix network combines the summaries at distances 1, 2, 4, 8, ... lanes.

The combine operator is associative:

`(P_hi,G_hi) o (P_lo,G_lo) = (P_hi & P_lo, G_hi | (P_hi & G_lo))`

This implementation is a Kogge-Stone-style prefix lattice over 4-bit groups. It computes all group prefixes in logarithmic stages. The local 4-bit cells then calculate the sum bits using their incoming group carry.

## Widths and verification

- 32-bit: 8 local 4-bit lanes, 3 prefix stages.
- 64-bit: 16 local 4-bit lanes, 4 prefix stages.
- CI tests 100,000 deterministic pseudo-random operand/carry vectors for each width against an independent extended-width arithmetic reference.

The existing exhaustive 8-bit tests and 16-bit tests remain enabled.

## MatrixFlow research question

The network creates explicit levels of structure: bit-level logic, 4-bit local cells, and multi-lane prefix interaction. This is a candidate computational lattice, not yet evidence of computational amplification or a clockless physical implementation.

The Kogge-Stone family trades more prefix nodes and wiring for bounded prefix depth. The next useful comparisons are Brent-Kung and sparse-prefix variants, followed by target-specific synthesis, timing, routing, and power measurements.
