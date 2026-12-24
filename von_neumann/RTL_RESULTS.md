# RTL verification and generic synthesis results

Date: 2026-12-24  
Branch: `mf-von-neumann-architecture`  
Latest verification run: https://github.com/pirateal/MatrixFlow/actions/runs/51548714798  
Workflow commit: `b525d9273e7f16c13c4ebf759170ca2527058b6d`

## Functional verification

The latest workflow passed both jobs:

- Python golden-model compile and unit-test suite.
- Icarus Verilog exhaustive ALU testbench.
- Four adder implementations compared against an independent 9-bit arithmetic reference over 131,072 input vectors (256 × 256 × 2).

The four adder implementations are ripple, two-block CLA, expanded flat lookahead, and hierarchical group-prefix.

## Flattened generic synthesis

Yosys 0.52, using the same `hierarchy; proc; flatten; opt; stat` flow:

| Top module | Generic internal cells |
|---|---:|
| `matrixflow_ripple_adder8` | 48 |
| `matrixflow_block_cla_adder8` | 60 |
| `matrixflow_prefix_adder8` (expanded flat lookahead) | 103 |
| `matrixflow_hierarchical_prefix_adder8` (group P/G) | 40 |
| `matrixflow_alu8` | 76 |

Within this particular generic synthesis flow, the hierarchical group-prefix design has the smallest reported cell total of the four adder implementations. This is a promising structural result, not yet evidence of a faster, lower-power, or physically smaller circuit.

These are Yosys generic internal-cell statistics, not physical gate counts, FPGA LUT counts, ASIC area, delay, or power. No target library/device, timing constraints, placement, routing, or activity-based power analysis was used. The designs also expose different internal signal structures, so the count is only a first-order comparison.

## Engineering interpretation and next experiment

The group operator is associative:

`(P_hi,G_hi) o (P_lo,G_lo) = (P_hi P_lo, G_hi + P_hi G_lo)`

The hierarchical implementation composes local bit-pairs into 4-bit and 8-bit groups. This creates explicit intermediate state that can be represented as MatrixFlow axes or lattice coordinates rather than expanding every carry into a long sum-of-products expression.

Next, scale the exact same structures to 16 and 32 bits, measure generic cell growth, then add target-specific FPGA synthesis and timing. MatrixFlow earns an architectural claim only if the functional equivalence and physical measurements support it.
