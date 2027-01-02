# MatrixFlow bit-sliced logic experiment — 2027-01-02

## Concept

A 64-bit machine word represents 64 independent Boolean values. Each bit
position is a logical lane. A single machine-word Boolean expression therefore
updates 64 circuit lanes in parallel, subject to the CPU's ordinary execution
semantics.

This is not 64 independent CPU instructions and it is not physical parallel
hardware. It is bit-parallel computation using existing integer registers and
ALU operations.

## Implementation

`bitslice_native.c` implements:
- A generic two-input LUT2 using four truth-table masks.
- A full-adder using XOR/AND/OR bitwise expressions.
- 64-lane truth-table tests for all 16 LUT2 descriptors.
- Full-adder validation for every input combination.
- 10,000 randomized 64-lane batches (640,000 lane cases).
- A benchmark against a scalar-per-lane reference over 65,536 batches.

The benchmark validates every output lane before timing. It compares the
scalar reference with a bit-sliced full-adder and reports measured speedup
without assuming the bit-sliced version wins.

## Important distinction

The generic LUT2 implementation uses four masked terms and is a correctness
reference. A synthesised Boolean expression for common functions (XOR, AND,
OR, majority, mux) can be much cheaper. The next compiler step should lower
LUT truth descriptors into minimal Boolean expressions or specialised
bit-sliced primitives, then schedule connected nodes to keep intermediate
bitsets in registers.

## Limits

- CPU-only standard C11; no CUDA, GPU or FPGA.
- 64 lanes per word; larger widths use arrays of words.
- The scalar baseline and bit-sliced benchmark both include output accumulation,
  but their work differs in loop overhead and popcount reduction. Treat the
  ratio as an initial microbenchmark, not an application-level speed claim.
- Run on x86 and ARM before making portability or performance claims.
