# 16-bit grouped carry architecture

The 16-bit unit composes four 4-bit CLA cells. Each local cell exposes group propagate (P_i) and group generate (G_i). The outer layer computes carries between blocks from those summaries, while each block computes its four internal bit sums.

For adjacent groups, the associative composition is:

`P_hi:lo = P_hi & P_lo`  
`G_hi:lo = G_hi | (P_hi & G_lo)`

The implementation expands the four block carry equations explicitly. It is a small hierarchical group-prefix design, not a claim that the RTL is asynchronous or clockless.

## Verification

The CI test applies 100,000 deterministic pseudo-random 16-bit operand/carry vectors against a 17-bit arithmetic reference. The existing 8-bit ALU and four 8-bit adder topologies retain exhaustive 131,072-vector tests.

## Why this matters for MatrixFlow

The 4-bit blocks are local computational cells; their `(P,G)` summaries form a second, higher-dimensional layer. This is a concrete test of hierarchical computation: local detail is reduced to a compact boundary state, combined at the next level, and used to drive the local results. It is not lossy compression: `P,G` are sufficient carry-boundary summaries for this operation, while the original operands remain present for the sum bits.

The CI workflow also runs Yosys generic synthesis for this 16-bit top module, alongside the existing 8-bit comparisons.
