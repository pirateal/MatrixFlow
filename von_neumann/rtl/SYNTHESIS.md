# Adder topology comparison

The RTL now contains three 8-bit adders with the same input/output contract:

1. `matrixflow_ripple_adder8`: eight chained local full-adder cells.
2. `matrixflow_block_cla_adder8`: two 4-bit carry-lookahead cells.
3. `matrixflow_prefix_adder8`: expanded 8-bit carry-lookahead equations.

`tb_adder_topologies.v` checks all 131,072 combinations of A, B and carry-in against the exact 9-bit arithmetic result.

The CI synthesis step should synthesize each adder as its own top-level design using the same Yosys version and generic flow. Generic cell counts are useful for structural inspection but are not comparable to physical gate area without technology mapping. For a proper performance comparison, also record critical path, fanout and routed interconnect on the same FPGA/ASIC target.

The full expanded 8-bit lookahead equations may have high fan-in and wiring cost. A balanced prefix tree (e.g. Kogge-Stone, Brent-Kung or Sklansky) is a separate topology and should not be conflated with a flat expanded equation.
