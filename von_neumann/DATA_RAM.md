# 16 x 8-bit data RAM experiment

## Interface and semantics

This experiment compares three storage organizations with equal capacity:

- Conventional: sixteen 8-bit words.
- MatrixFlow dynamic bit-plane: eight 16-bit bit planes, one plane per bit position, with variable bit selection.
- MatrixFlow decoded bit-plane: the same eight planes, with explicit one-hot address decode and masked-OR read selection.

All modules expose the same interface: one 4-bit address, one asynchronous read port, and one synchronous write port. A write updates the selected location on the rising clock edge. Read data is combinationally selected using the current address. There is no reset or initialization in the hardware modules; contents are undefined until written.

The testbench initializes every address through the write interface, exercises walking-one and complementary patterns, then performs 10,000 deterministic pseudo-random writes and multiple reads after each write. All three variants are checked against the same expected memory array.

## Verification

GitHub Actions run 51556730524 passed the three-way testbench. The output reported:

`PASS: conventional, dynamic bit-plane, and decoded bit-plane 16x8 RAMs matched for initialization, bit patterns, and 10000 randomized writes`

## Generic synthesis results

Yosys 0.52, using `proc; flatten; opt; stat`, produced:

| Metric | Conventional | Dynamic bit-plane | Decoded bit-plane |
|---|---:|---:|---:|
| Logical capacity | 128 bits | 128 bits | 128 bits |
| Generic cells | 5 | 43 | 176 |
| Wire bits | 42 | 603 | 310 |
| Inferred memory bits | 128 | 0 | 0 |
| Memory read/write cells | 1 / 1 | 0 / 0 | 0 / 0 |

The conventional array remains an inferred memory. The dynamic bit-plane implementation is lowered into registers and selection/shift logic. The decoded bit-plane implementation is lowered into 128 enabled flops plus explicit decode and reduction logic. The explicit decoder reduces wire-bit count relative to the dynamic-index bit-plane form, but increases generic cell count substantially.

This is an important negative result: transposition and explicit decode do not by themselves preserve memory inference or demonstrate a hardware advantage. The conventional implementation is the clear winner in this generic synthesis experiment. The next design must preserve a memory primitive or show an advantage in a different target-specific architecture.

These are generic synthesis statistics, not mapped SRAM area, timing, routing, power, or proof of a physical advantage. A meaningful implementation comparison must use the same target technology, memory macros, constraints, and mapping flow.

## Next integration step

Before connecting RAM to the CPU, develop a MatrixFlow memory organization that retains efficient memory inference or has a target-specific reason to use distributed registers. Then connect the selected RAM through a defined load/store encoding and explicit memory address/data/write-enable signals. The current CPU still uses an external instruction ROM and has no integrated data-memory path.
