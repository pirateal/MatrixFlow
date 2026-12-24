# 16 x 8-bit data RAM experiment

## Interface and semantics

This experiment compares three storage organizations with equal capacity:

- Conventional: sixteen 8-bit words.
- MatrixFlow dynamic bit-plane: eight 16-bit bit planes, one plane per bit position, with variable bit selection.
- MatrixFlow decoded bit-plane: the same eight planes, but with an explicit one-hot address decoder and masked-OR read selection.

All modules expose the same interface: one 4-bit address, one asynchronous read port, and one synchronous write port. A write updates the selected location on the rising clock edge. Read data is combinationally selected using the current address. There is no reset or initialization in the hardware modules; contents are undefined until written.

The testbench initializes every address through the write interface, then exercises walking-one and complementary patterns, followed by 10,000 deterministic pseudo-random writes and multiple reads after each write. All three variants are checked against the same expected memory array.

## Verification

GitHub Actions run 51556347048 passed the conventional and dynamic bit-plane RAM comparison. Its test output reported:

`PASS: conventional and MatrixFlow 16x8 RAM matched for initialization, bit patterns, and 10000 randomized writes`

The explicit decoded variant is now included in the same testbench and will be validated by the subsequent workflow run.

## Generic synthesis result: first bit-plane layout

Yosys 0.52, using `proc; flatten; opt; stat`, produced these results:

| Metric | Conventional | Dynamic bit-plane |
|---|---:|---:|
| Logical capacity | 128 bits | 128 bits |
| Generic cells | 5 | 43 | 176 |
| Wire bits | 42 | 603 | 310 | 310 |
| Wire bits | 42 | 603 |
| Inferred memory bits | 128 | 0 | 0 |
| Memory read/write cells | 1 / 1 | 0 / 0 | 0 / 0 |

The conventional array remains an inferred memory. The dynamic bit-plane implementation is lowered into registers and selection/shift logic. The decoded bit-plane implementation is lowered into 128 enabled flops plus explicit decode and reduction logic. The explicit decoder reduces wire-bit count relative to the dynamic-index bit-plane form, but increases generic cell count substantially. These are useful negative results: transposition and explicit decode do not by themselves preserve memory inference or demonstrate a hardware advantage.

The decoded variant replaces variable bit-select operations with explicit one-hot decode and masked-OR read selection. GitHub Actions run 51556730524 passed the three-way testbench, including the same directed patterns and 10,000 deterministic randomized writes. Its generic synthesis result is 176 cells and 310 wire bits, with 128 enabled flip-flop cells, 15 equality decoders, and eight reduction-OR cells. It eliminates the dynamic shift cells, but expands the storage into 128 individual enabled flops and has more generic cells than either other representation.

These are generic synthesis statistics, not mapped SRAM area, timing, routing, power, or proof of a physical advantage. A meaningful implementation comparison must use the same target technology, memory macros, constraints, and mapping flow.

## Next integration step

Once the decoded layout is characterized, connect a selected RAM implementation to the CPU using a defined load/store encoding and explicit memory address/data/write-enable signals. The current CPU still uses an external instruction ROM and has no integrated data-memory path.
