# MatrixFlow Two-Layer Recurrent FP4 Lattice

## Purpose

This experiment extends the verified single-layer 4x4 recurrent FP4 lattice into two coupled 4x4 layers. Each layer contains 16 processing cells, for 32 dot-product processing elements total.

The purpose is to test whether distinct nonlinear transforms can exchange information through local cross-layer feedback while preserving deterministic, timestep-wide state updates.

## Data layout and lane mapping

Each cell executes one 16-lane E2M1 dot product.

| Lane | Layer A input | Layer B input |
|---:|---|---|
| 0 | A centre | B centre |
| 1 | A left | B left |
| 2 | A right | B right |
| 3 | A up | B up |
| 4 | A down | B down |
| 5 | B centre | A centre |
| 6 | B left | A left |
| 7 | B right | A right |
| 8 | B up | A up |
| 9 | B down | A down |
| 10–15 | zero | zero |

Boundary samples are clamped to the centre cell. Both layers read the same old-state snapshot. Their next-state values are written to inactive banks, and both active-bank selectors advance only after the all-32-cells completion event is accepted.

## Distinct transforms

Layer A uses E2M1 weight codes in lane order:

`[2, 9, 1, 9, 1, 1, 9, 2, 1, 9]`

Layer B uses:

`[2, 1, 9, 1, 9, 9, 2, 1, 9, 1]`

All remaining six lanes have zero weight. The two transformations are deliberately directional and different. The dot-product result is rounded back to E2M1 FP4 at every timestep, so the recurrence includes quantisation and saturation.

## Eight-step golden vector

Seed:
- Layer A cell 5 = FP4 code 4; cell 10 = code 2.
- Layer B cell 6 = FP4 code 2; cell 9 = code 4.
- All other cells are zero.

After eight timesteps, the Python reference and Icarus RTL agree exactly:

- Layer A: `7f7276f7e7fffe7f`
- Layer B: `07267f777ef7f7ff`

The RTL testbench also holds the first completion event under back-pressure and verifies that neither layer advances before the ready handshake. It checks the all-32-cells completion mask and the eight accepted events.

## GitHub CPU validation

The Ubuntu Actions run completed successfully:
- Python compile and five two-layer unit tests.
- Eight-step two-layer demonstration.
- Original 4x4 RTL simulation.
- Two-layer RTL simulation against the Python golden vector.
- Yosys synthesis of both RTL designs.

Yosys reported 179,822 generic cells for the two-layer top-level design in this synthesis flow. This is a tool-specific generic logic count, not an FPGA LUT count, ASIC standard-cell area, timing result, power estimate, or measured speedup. The same flow reported 90,430 generic cells for the original one-layer top-level, so the two-layer design is roughly twice the generic logic footprint in this synthesis configuration.

## What this establishes and what it does not

Established:
- A deterministic two-layer FP4 reference model.
- Two distinct per-layer transformations and cross-layer feedback.
- Snapshot semantics and coordinated state-bank commit.
- Exact eight-step agreement between the reference model and RTL simulation.
- Successful Yosys synthesis.

Not established:
- Physical FPGA implementation or timing closure.
- Silicon area, power, clock frequency, or energy per operation.
- Performance advantage over a conventional CPU/GPU implementation.
- Scaling beyond two 4x4 layers.

## Next engineering milestone

The next useful experiment is parameterising the number of layers and separating the local dot-product datapath from the lattice interconnect. Then measure synthesis area and timing across 1, 2, and 4 layers, and compare the local-state traffic model against a conventional memory-backed implementation.
