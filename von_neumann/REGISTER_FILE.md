# MatrixFlow 8x8 register-file experiment

## Architectural contract

This block is an 8-register by 8-bit register file with:

- Two independent asynchronous read ports.
- One synchronous write port, committed on the rising edge of `clk`.
- Synchronous active-high reset that clears all stored registers.
- Register address zero hardwired to zero; writes to address zero are ignored.
- Read addresses and write address are three bits, covering registers 0 through 7.

The two read ports observe the current stored state between clock edges. A write becomes visible after the active edge. There is no combinational write-through bypass. Reset has priority over write enable.

## Two equivalent state layouts

The scalar reference stores eight byte-wide words:

`registers[register_index] = byte_value`

The MatrixFlow representation transposes the state into eight bit planes:

`planes[bit_index][register_index] = one_bit`

For example, bit plane 0 contains bit 0 from all eight registers. Reading a register gathers one bit from each plane; writing a register updates one column across the planes. Register zero's column is forced to zero.

This is a change in state organization, not an automatic reduction in storage: both layouts represent 56 writable state bits (seven 8-bit registers). The experiment should measure whether the transposed form changes mapped muxing, fan-out, locality, or routing after synthesis. It must not claim a storage reduction merely because the data is arranged as a matrix.

## Verification

- Python golden model and MatrixFlow bit-plane model are compared cycle by cycle.
- Directed data patterns include zero, all ones, alternating bits, and walking ones.
- Deterministic randomized test sequences include writes, disabled writes, writes to register zero, and resets.
- RTL testbench checks all 64 pairs of read addresses after state transitions and verifies reset and write semantics.

## Next measurement

Synthesize a conventional word-oriented register file and this bit-plane version with the same width, port count, reset/write semantics, target library, and constraints. Compare generic cell counts first, then technology-mapped mux/flop counts, fan-out and routed timing. The two layouts should be functionally equivalent before interpreting any physical result.
