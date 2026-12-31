# Adder topology synthesis comparison

All four 8-bit adders implement unsigned addition with a carry-in and return a 9-bit result split into `sum` and `carry_out`.

| Module | Structure |
|---|---|
| `matrixflow_ripple_adder8` | Eight serial full-adder cells |
| `matrixflow_block_cla_adder8` | Two 4-bit carry-lookahead blocks cascaded |
| `matrixflow_prefix_adder8` | Fully expanded carry equations (flat lookahead; not a balanced prefix tree) |
| `matrixflow_hierarchical_prefix_adder8` | Hierarchical 2/4/8-bit group P/G network |

The group-combine operator is:

```
(P_hi, G_hi) o (P_lo, G_lo)
  = (P_hi & P_lo, G_hi | (P_hi & G_lo))
```

This operator is associative. The hierarchical design explicitly composes adjacent bit groups, making the intermediate group-propagate and group-generate terms visible for MatrixFlow multidimensional representations.

## Verification

The Icarus Verilog testbench checks all 256 × 256 operand pairs and both carry-in values (131,072 vectors) against an independent 9-bit arithmetic reference. The same exhaustive test is applied to all four implementations.

## Synthesis discipline

CI runs Yosys 0.52 with the same generic flow for each design: process lowering, hierarchy flattening, optimization, and statistics. Generic cell totals are a structural proxy only. They are not mapped gate counts, FPGA LUTs, ASIC area, timing, routing, or power.

The expanded flat lookahead is expected to trade more parallel Boolean terms and fan-in for fewer logical carry dependencies. The hierarchical group network exposes a more regular structure, but only technology-specific mapping and timing can determine whether it is advantageous.
