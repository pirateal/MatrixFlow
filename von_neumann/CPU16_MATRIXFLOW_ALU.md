# 16-bit MatrixFlow 4x4 carry-lattice ALU experiment

## Purpose

This experiment changes the arithmetic network rather than only transposing storage. It compares a conventional 16-bit addition operator against a 4x4 grouped carry network intended as a small MatrixFlow lattice candidate.

## Candidate structure

For each bit position:

- Propagate: P[i] = A[i] XOR B[i]
- Generate: G[i] = A[i] AND B[i]

Each group contains four adjacent bit positions. A local four-bit carry network computes the group's generate term and the group propagate term is the AND of its four propagate bits. Four group carry terms are then formed with explicit lookahead equations. The sum planes are reconstructed using the incoming group carry and the local bit propagate/generate terms.

The group structure is 4 groups x 4 bit positions. It is not a clockless circuit; it is ordinary combinational Boolean logic with a conventional clocked CPU around it.

## Verification

The testbench checks arithmetic edge cases, every individual bit position, and 50,000 deterministic randomized operations across ADD, XOR, AND and OR. Both candidate and reference are compared to an independently computed expected result and carry.

## What this does not establish

A hand-structured carry network is not automatically faster, smaller, lower power or more suitable for an FPGA/ASIC than the synthesis tool's native adder. The workflow collects Yosys generic cell statistics for both variants. Timing and physical claims require technology mapping and timing analysis. This is a testable arithmetic-topology candidate, not evidence of computational amplification.
