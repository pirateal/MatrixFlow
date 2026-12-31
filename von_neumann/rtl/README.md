# MatrixFlow RTL: first compositional ALU

This directory is the first synthesizable hardware expression of the von Neumann branch's ALU experiment.

## Hierarchy

- `matrixflow_full_adder_cell`: local Boolean transition cell (A, B, Cin) -> (Sum, Cout).
- `matrixflow_cla4_cell`: four-bit carry-lookahead group exposing group propagate and generate.
- `matrixflow_alu8`: two 4-bit cells composed into an 8-bit ALU.

ALU operation encoding:

| op | operation |
|---|---|
| 00 | 8-bit addition with carry-in |
| 01 | XOR |
| 10 | AND |
| 11 | OR |

Flags: carry-out for addition, zero, negative (MSB), and signed overflow. Logic operations clear carry and overflow.

## Verification

`tb_matrixflow_alu8.v` exhaustively checks all A/B byte pairs and both carry-in values. Each combination tests add, XOR, AND and OR. The Python reference tests remain independent and provide a second check.

## Synthesis discipline

Use the same tool version and target constraints for every alternative. Generic Yosys statistics are a structural proxy only; they are not ASIC area, routed timing, or measured power. FPGA/ASIC comparisons require a defined target device/library and constraints.
