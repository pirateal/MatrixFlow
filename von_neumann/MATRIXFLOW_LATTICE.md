# MatrixFlow local truth lattice

## Local cell

The smallest arithmetic transition has three binary input coordinates:

`(A, B, CarryIn) ∈ {0,1}³`

and two output planes:

`Sum = A XOR B XOR CarryIn`

`CarryOut = (A AND B) OR ((A XOR B) AND CarryIn)`

The complete local state space contains exactly eight input cells. The Python reference stores this as a coordinate-indexed lattice and exposes separate sum and carry output planes.

## Composition axis

A four-bit adder is not four independent truth tables. It is a composition of four local cells along a dependency axis:

`bit_position × (A, B, CarryIn)`

The carry output from position i becomes the carry input at position i+1. The recorded path is useful for debugging and later comparing alternate layouts.

## Why this is useful

This gives MatrixFlow a concrete primitive with explicit dimensions and exact semantics. We can now test alternative compositions:

- serial ripple: each local carry feeds the next cell;
- group carry: summarize a block with propagate and generate;
- prefix network: combine group summaries in a tree;
- multidimensional batch: evaluate independent lanes together while preserving each lane's carry dependencies.

A larger tensor is not automatically a better circuit. The next useful comparison is between these topologies under identical RTL synthesis constraints, then on an actual FPGA target. Keep the truth-lattice model as the functional oracle for any generated hardware.
