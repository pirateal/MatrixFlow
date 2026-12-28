# MatrixFlow asynchronous FP4 synthesis inspection

The single-tile and 2×2 RTL simulations now pass. This stage asks a separate
question: does a generic synthesis frontend preserve each Muller C-element as
latch-based state, without inferring an edge-triggered flip-flop or adding a
clock port?

## Flow

Yosys reads the SystemVerilog tile and array, checks hierarchy, runs process
lowering, flattens the four-tile network, optimizes the generic netlist, runs
structural checks, and writes JSON.

The workflow checks that the flattened 2×2 netlist contains exactly four
inferred latch cells, no DFF-style edge-triggered storage, and no clock/clk
port. It retains the Yosys log and JSON netlist as workflow artifacts.

## Interpretation

A generic inferred latch is evidence that the RTL's state-holding element
survives front-end synthesis. It does not prove that a particular FPGA can
implement a hazard-free Muller C-element, that asynchronous timing constraints
are satisfied, or that the design is physically clockless in every component.
Device-specific mapping, placement/routing, metastability analysis and timing
characterization remain necessary.

This is a synthesis-structure gate, not an area, power, throughput or silicon
validation result.
