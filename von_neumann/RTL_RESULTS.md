# RTL verification and generic synthesis results

Date: 2026-12-24  
Branch: `mf-von-neumann-architecture`  
Flattened synthesis and exhaustive verification run: https://github.com/pirateal/MatrixFlow/actions/runs/51548304053  
Verified source commit: `9a9b9f8d76656ad2275426130078fb3efe20248c`

## Functional verification

The latest workflow passed both jobs:

- Python golden-model compile and unit-test suite.
- Icarus Verilog exhaustive ALU testbench.
- Four adder implementations compared against the independent 9-bit reference over 131,072 input vectors (256 × 256 × 2).

## Flattened generic synthesis

Yosys 0.52, using the same `hierarchy; proc; flatten; opt; stat` flow:

| Top module | Generic internal cells |
|---|---:|
| `matrixflow_ripple_adder8` | 48 |
| `matrixflow_block_cla_adder8` | 60 |
| `matrixflow_prefix_adder8` (expanded flat lookahead) | 103 |
| `matrixflow_alu8` | 76 |

The hierarchical group-prefix adder is added in the next comparison iteration; the above counts are the baseline from the completed run and must not be mixed with future runs unless the tool version and synthesis flow are identical.

These are Yosys generic internal-cell statistics, not physical gate counts, FPGA LUT counts, ASIC area, delay, or power. No target library/device, timing constraints, placement, routing, or activity-based power analysis was used.

## Engineering interpretation

The expanded flat lookahead has the largest generic cell count of the three adder variants in this flow. This does not prove it is slower or less efficient in a real implementation; its fan-in and path structure need target-specific timing analysis.

The next test adds a hierarchical group P/G network. Its group-combine operation is associative:

`(P_hi,G_hi) o (P_lo,G_lo) = (P_hi P_lo, G_hi + P_hi G_lo)`

This makes the intermediate group structure explicit and gives MatrixFlow a concrete substrate for testing multidimensional grouping, shared intermediate terms, and alternative evaluation schedules.
