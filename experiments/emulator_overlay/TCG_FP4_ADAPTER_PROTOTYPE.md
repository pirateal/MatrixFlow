# MatrixFlow TCG / FP4 Adapter Prototype

## Purpose

This is the first executable adapter experiment after the QEMU TCI baseline. It does **not** modify QEMU or claim to be a drop-in QEMU backend. It defines a small normalized TCG-like operation subset and evaluates it through MatrixFlow's four-bit LUT2 primitive.

## Data representation

A 64-bit guest value is represented as 64 bit planes. Each plane is a 64-bit host word; lane j in every plane is bit i of guest value j. A tile therefore executes 64 independent 64-bit guest values using 64 plane words (512 bytes per operand/result).

The LUT2 descriptor contains four truth-table bits. Truth-table address is (A << 1) | B. The implemented basis includes XOR (0x6), AND (0x8), OR (0xE) and NOT (0x3, with the second input tied low). Addition and subtraction are ripple-carry compositions of those LUT2 functions.

## Initial operation coverage

- Register semantics: MOV, MOVI
- Boolean: AND, OR, XOR
- Arithmetic: 64-bit modular ADD, SUB
- Shifts: SHL, SHR, arithmetic SAR with immediate shift amount
- Conditions: EQ, NE, unsigned less-than ULT, signed less-than SLT

The prototype batches one operation across 64 independent values. It does not yet implement TCG temporaries, guest condition-code side effects, memory operations, exceptions, helper calls, atomics, vector ISA operations or QEMU's translator ABI.

## Validation

The GitHub Actions test checks all 16 LUT2 truth tables, then differentially compares every supported operation against independent scalar C semantics using deterministic randomized 64-bit inputs. The default run covers 1,000 batches × 14 operations × 64 lanes = 896,000 lane cases.

## Integration sequence

1. Validate the standalone operation semantics.
2. Add TCG opcode normalization and explicit width/sign metadata.
3. Compare normalized operations against QEMU TCI on generated guest instruction sequences.
4. Measure packing, execution and unpacking separately; compare against scalar and QEMU TCI.
5. Only after semantic and performance evidence, build a version-pinned QEMU TCG adapter.

## Interpretation

This is a software bit-sliced circuit evaluator executing on a conventional host CPU. It tests whether MatrixFlow's FP4 circuit representation can serve as a compact operation backend. It does not physically reconfigure CPU cache SRAM, implement asynchronous silicon, or prove acceleration of complete x86 programs.
