# 16-bit CPU register-file layout experiment

## Interface and semantics

The register file contains eight 16-bit architectural registers, two asynchronous read ports and one synchronous write port. R0 always reads as zero and writes to R0 are ignored. Synchronous reset clears all writable state. Both layouts implement identical behaviour.

## Physical representations

- Conventional: eight 16-bit words, with 112 writable state bits (R1-R7).
- MatrixFlow bit-plane: sixteen planes, each seven bits wide; plane b stores bit b of R1-R7. This is also 112 writable state bits.

The bit-plane layout is a transposition of the same logical state. It is not assumed to reduce area or improve timing. The RTL comparison and Yosys generic statistics determine whether the read/write selection structure changes favourably.

## Verification

The testbench instantiates both layouts with identical inputs. It checks every pair of read addresses after reset, walking-one and walking-zero patterns for each writable register, ignored writes to R0, and 3,000 deterministic randomized writes. After each write it checks all 64 combinations of the two read ports.

## Interpretation

This isolates the register-file representation from the CPU controller and ALU. It gives the unified CPU a reusable MatrixFlow state-storage candidate. Generic synthesis counts are only an early structural comparison; mapped area, timing, fan-out, routing and power require a target technology and implementation flow.
