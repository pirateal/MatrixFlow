# Brent-Kung group-prefix adder experiment

## Purpose

Compare a sparse Brent-Kung-style prefix network with the existing dense Kogge-Stone-style prefix network. Both designs use identical 4-bit local CLA lanes and the same group propagate/generate algebra, so the topology of the inter-lane network is the principal variable.

## Group operator

For a high group and a low group:

`(P_hi,G_hi) o (P_lo,G_lo) = (P_hi & P_lo, G_hi | (P_hi & G_lo))`

The operator is associative. A prefix summary for lanes 0 through k determines the carry entering lane k+1:

`C[k+1] = G[ k:0 ] | (P[ k:0 ] & carry_in)`

## Network structure

- Kogge-Stone-style version: every lane prefix is updated at each power-of-two distance. This gives logarithmic prefix depth with a relatively dense set of prefix nodes and longer horizontal wiring.
- Brent-Kung-style version: an up-sweep builds summaries at power-of-two boundaries; a down-sweep fills the missing prefixes. It uses fewer combine nodes at the cost of a greater maximum prefix depth than Kogge-Stone.

Both networks are built over 4-bit lane summaries, not individual bit positions. They are therefore group-prefix implementations, not full bit-level textbook topologies.

## Verification contract

The shared testbench applies the same 100,000 deterministic operand/carry vectors to:
- Kogge-Stone-style 32-bit and 64-bit wrappers.
- Brent-Kung-style 32-bit and 64-bit wrappers.

Each output is compared with an independent extended-width arithmetic reference. The testbench is part of the GitHub Actions RTL job.

## Measurement discipline

Yosys generic internal cell totals are a first structural metric only. They do not establish physical area, speed, power, or routing cost. Compare:
- flattened generic cell count,
- prefix-combine node count,
- theoretical group-prefix depth,
- fan-out and wiring demand,
- target-specific FPGA LUTs and timing once a device is selected.

The goal is to identify a useful MatrixFlow hierarchy: local arithmetic cells expose compact P/G boundary state, while a second-level interaction lattice resolves long-range dependencies. The design remains conventional combinational Boolean logic; this experiment does not demonstrate clockless operation or energy-free computation.
