# 16-bit MatrixFlow ALU topology experiments

## Purpose

This experiment compares four functionally equivalent 16-bit ALU implementations. The goal is to test whether deliberately structured carry networks offer useful hardware trade-offs, not to assume that a lattice representation is inherently faster or smaller.

## Implementations

- **Layout 0 — native reference:** conventional 17-bit RTL addition.
- **Layout 1 — 4×4 grouped carry lattice:** sixteen bit positions are partitioned into four groups. Each group computes local generate and propagate terms; group carries are expanded with lookahead equations.
- **Layout 2 — 16-bit Kogge–Stone-style parallel-prefix lattice:** each bit starts with P[i] = A[i] XOR B[i] and G[i] = A[i] AND B[i]. Four prefix stages combine ranges of 1, 2, 4 and 8 bits using (G_hi,P_hi) o (G_lo,P_lo) = (G_hi OR P_hi*G_lo, P_hi*P_lo). The final prefix generate terms supply carry-ins to the sum plane.

- **Layout 3 — 16-bit Brent–Kung group-prefix lattice:** four 4-bit arithmetic lanes are summarized by group propagate/generate pairs. An up-sweep builds larger summaries and a down-sweep fills intermediate prefixes. This uses fewer prefix nodes than a dense Kogge–Stone network at the cost of additional logical stages.\n\nThe two prefix candidates are architectural alternatives, not claims of superior physical implementation.

## Verification

The testbench checks directed carry boundaries, every individual bit position, and 50,000 deterministic randomized operations across ADD, XOR, AND and OR. All four designs are compared against an independently calculated expected result and carry.

## Synthesis interpretation

The workflow runs Yosys generic statistics before and after techmap lowering. Lowered generic-cell counts are useful for a first structural comparison, but they are not standard-cell area, routed wire cost, maximum frequency, power or energy. A fair physical comparison needs a target library or FPGA device, timing constraints and placement/routing.

## Hypotheses to test

- The 4×4 grouping may trade extra local logic for shorter carry dependency chains.
- The full prefix candidate may reduce logical carry depth at the cost of more nodes and wiring.
- Neither claim is accepted until synthesis and timing measurements support it.

No implementation here is clockless. The CPU remains synchronous; these ALUs are combinational datapaths between clocked state elements.


## First measured synthesis comparison (Yosys 0.52)

The GitHub Actions workflow ran `proc; flatten; opt; techmap; opt; stat` for all three ALU layouts. Lowered generic results:

| Layout | Description | Generic cells | Wire bits |
|---|---|---:|---:|
| 0 | Native arithmetic reference | 205 | 249 |
| 1 | 4×4 grouped carry lattice | 208 | 317 |
| 2 | Kogge–Stone-style prefix lattice | 274 | 358 |

The 4×4 candidate is close to the reference in generic cell count (+3 cells), but retains more intermediate wire bits (+68). The full prefix candidate uses 69 more cells than the 4×4 design and 69 more than the reference (+33.7% versus reference). This is consistent with its denser prefix network, but generic wire-bit counts are not routed wire length or capacitance.

These measurements do not establish clock frequency, delay, power, energy, standard-cell area or FPGA resource use. The four-way ALU comparison is now included in the integrated CPU equivalence test, and Brent–Kung has been added to the measured set.


### Four-way comparison after Brent–Kung was added

GitHub Actions run [#189](https://github.com/pirateal/MatrixFlow/actions/runs/51569171019) passed on commit `ecc0a9c6f0eb5d5afbfe69e766f232e8ce4a19bc`. The testbench matched all four ALUs on directed cases and 50,000 deterministic randomized cases; the integrated CPU test also verified all eight register-file/ALU combinations against the same program.

Yosys 0.52 `proc; flatten; opt; stat` results before techmap:

| Layout | Description | Generic cells | Wire bits |
|---|---|---:|---:|
| 0 | Native arithmetic reference | 205 | 249 |
| 1 | 4×4 grouped carry lattice | 208 | 317 |
| 2 | Kogge–Stone-style prefix | 274 | 358 |
| 3 | Brent–Kung group-prefix | 244 | 548 |

The native reference remains smallest in this pre-techmap view. Brent–Kung uses 30 fewer cells than Kogge–Stone, but has 190 more reported wire bits. The 4×4 lattice is close to native in cell count (+3), with 68 more wire bits.

The workflow also runs `techmap; opt; stat`; those lowered counts are a separate representation and should not be conflated with pre-techmap generic cells or physical area. No timing-constrained technology mapping or place-and-route has been performed yet, so these results do not identify a fastest implementation.

## Integrated CPU coverage

The unified 16-bit CPU test now runs eight combinations: two register-file layouts crossed with four ALU layouts (native, 4×4 grouped lattice, Kogge–Stone-style, and Brent–Kung). It compares architectural state cycle by cycle while executing the same instruction/data-memory program.
