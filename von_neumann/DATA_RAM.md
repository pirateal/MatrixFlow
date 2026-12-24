# 16 x 8-bit data RAM experiment

## Interface and semantics

This experiment compares two storage organizations with equal capacity:

- Conventional: sixteen 8-bit words.
- MatrixFlow: eight 16-bit bit planes, one plane per bit position.

Both modules expose the same interface: one 4-bit address, one asynchronous read port, and one synchronous write port. A write updates the selected location on the rising clock edge. Read data is combinationally selected using the current address. There is no reset or initialization in the hardware modules; contents are undefined until written.

The testbench initializes every address through the write interface, then exercises walking-one and complementary patterns, followed by 10,000 deterministic pseudo-random writes and multiple reads after each write.

## Verification

The testbench checks both implementations against the same expected memory array after each operation. This validates the specified single-port read/write behaviour and the equivalence of the two storage layouts for the exercised patterns.

## Synthesis interpretation

The two organizations contain the same logical capacity: 128 bits. Generic Yosys statistics are collected independently in CI. Those statistics are a structural proxy only; they are not mapped SRAM area, timing, routing, power, or evidence of a physical advantage. For FPGA/ASIC implementation, the inferred memory primitive and mapping constraints must also be inspected.

## Next integration step

Connect this RAM to the CPU using a defined load/store encoding and explicit memory address/data/write-enable signals. The current CPU still uses an external instruction ROM and has no integrated data-memory path.
