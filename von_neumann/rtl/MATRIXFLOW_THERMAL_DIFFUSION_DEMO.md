# MatrixFlow FP4 Thermal-Diffusion Demonstration

## Purpose

This demonstration runs a numerical physics workload through the existing
MatrixFlow 4x3 CPU/NPU shared-memory RTL prototype. It models heat spreading
through a 4x3 plate. Each of the twelve numerical processing elements (PEs)
calculates one cell's next temperature.

This is an RTL simulation, not a physical FPGA/ASIC measurement. It does not
claim FP4 is more accurate than FP32 or that the current prototype is faster
than a conventional processor.

## Physics model

For a uniform two-dimensional plate, the explicit heat equation is

    T_next = T + r * (T_left + T_right + T_up + T_down - 4*T)

where r = alpha * dt / dx^2. This demo uses r = 1/8, below the 2D
five-point explicit-grid stability bound of 1/4.

Rearranging gives

    T_next = 0.5*T_center + 0.125*(T_left + T_right + T_up + T_down)

The grid uses zero-flux edges: a neighbour beyond an edge is represented by
the edge cell itself. The Python FP32 reference uses the same boundary rule.

Temperatures are normalized, dimensionless simulation units. The default
initial condition is a single hot cell at 12 units, with all other cells zero.

## Mapping onto MatrixFlow

The 4x3 fabric has twelve numerical PEs, one for each grid cell. Each PE
receives a 16-lane E2M1 FP4 dot-product vector:

| Lane | Activation | Weight | Contribution |
|---|---|---|---|
| 0 | T_center / 2 | 1.0 | 0.5*T_center |
| 1 | T_left / 4 | 0.5 | 0.125*T_left |
| 2 | T_right / 4 | 0.5 | 0.125*T_right |
| 3 | T_up / 4 | 0.5 | 0.125*T_up |
| 4 | T_down / 4 | 0.5 | 0.125*T_down |
| 5..15 | 0 | 0 | 0 |

The scaling creates the stencil coefficients using representable E2M1
operands. The exact dot-product accumulator is exposed in quarter units
(accum_q2), so the next temperature is accum_q2 / 4. The hardware also returns
a rounded/saturated E2M1 result and overflow/inexact/underflow flags. Feedback
uses the wider accumulator, not the rounded FP4 result.

Five of each PE's sixteen lanes are active for this stencil: 60 active
products out of 192 available lane products per 4x3 batch.

The current loader still transfers a full 8-byte activation and 8-byte weight
vector for every PE. Consequently each batch reads 192 bytes, including eleven
zero lanes and repeated coefficient weights. Four-bit values are one-eighth
the size of FP32 values individually, but this padded memory interface does
not yet deliver an eightfold reduction in total system traffic. The counters
below expose that overhead rather than assuming it away.

## CPU, NPU, memory and lattice path

The 16-bit CPU programs the activation and weight base registers, starts the
NPU through MMIO, polls completion, then iterates over all twelve PE
selectors. It reads every accum_q2 value through the result MMIO register and
stores the twelve values into shared RAM at word addresses 0x80..0x8B.

The NPU loads 12 activation vectors and 12 weight vectors from shared RAM.
Each 64-bit vector is transferred as four 16-bit RAM words. This is 96
accepted NPU RAM word reads, or 192 bytes of input vectors per timestep.
The CPU stores twelve 16-bit results: another 24 bytes of result writeback.
The testbench counts CPU reads/writes, NPU reads, simultaneous request
contention, NPU batch cycles and total CPU-to-halt cycles. A symbolic lattice
completion event is also required for a successful batch.

For the simulation, the testbench preloads activation and weight regions
before releasing reset. This isolates the implemented hardware path (CPU
configuration/start/readback plus NPU shared-memory reads). It does not yet
measure CPU software copying the input arrays into RAM.

## Iterative execution

The verifier runs multiple timesteps. For each step it prepares the next FP4
vectors from the previous hardware accumulator outputs, initializes the RTL
simulation and executes one complete CPU-controlled NPU batch. The FP32
reference advances independently using the unquantized state. Maximum
absolute error and RMSE are reported at each step; an optional CSV contains
per-cell history for plotting.

The loop is currently host-orchestrated between batches. There is no on-chip
feedback scheduler that automatically routes a cell's result into the next
timestep yet. Retaining the grid in local memory and scheduling repeated
stencil passes from the lattice/controller is a clear next optimization.

## Run

Requirements: Python 3.11+, Icarus Verilog (iverilog and vvp).

Run independent model tests:

    python -m unittest discover -s experiments/von_neumann -p "test_matrixflow_thermal_diffusion.py" -v

Run six RTL-backed physics timesteps:

    python experiments/von_neumann/verify_matrixflow_thermal_diffusion.py --steps 6

Write a CSV history:

    python experiments/von_neumann/verify_matrixflow_thermal_diffusion.py --steps 6 --csv thermal_history.csv

## What is measured

The validator checks every PE against the bit-accurate Python E2M1 oracle,
checks the CPU shared-RAM readback of all twelve exact accumulators, and
checks symbolic completion. It reports:
- NPU start-to-done RTL clock cycles, including vector loads and completion;
- CPU/setup/readback cycles outside the NPU interval;
- 96 NPU RAM word reads (192 input bytes);
- 12 CPU result-word writes (24 output bytes);
- CPU shared-memory reads and cycles of CPU/NPU request contention;
- FP4 versus FP32 maximum error and root-mean-square error.

RTL simulation cycles are not elapsed hardware time or target clock-frequency
measurements. Host Python orchestration and simulator process startup are not
included in RTL cycle counters. No CPU-vs-NPU speedup, energy saving, area
advantage or physical clockless behaviour is claimed.

## Next engineering gates

1. Add an on-chip multi-step scheduler and local state storage so timesteps do
   not require host reseeding.
2. Reuse constant stencil coefficients and support activation broadcast to
   reduce repeated loads.
3. Compare FP4, FP8, FP16 and FP32 across larger grids and longer simulations.
4. Sweep numerical scaling and residual correction to control low-temperature
   quantization error.
5. Measure throughput and energy on a specified FPGA/ASIC target after place
   and route.
