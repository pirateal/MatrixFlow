# MatrixFlow Recurrent FP4 Lattice Scaling Results

## Scope

This experiment tests a parameterised recurrent lattice with 1, 2, and 4 layers. Each layer is a 4x4 grid containing 16 FP4 processing cells. Each cell executes one 16-lane E2M1 dot product per timestep. Each layer reads its own five-point stencil and a five-point stencil from the next layer in a cyclic connection.

The model and RTL use two state banks. All layers read the old active bank, write their results into inactive banks, and advance the active bank only after one global completion event is accepted.

## Eight-timestep CPU-runner verification

GitHub Actions run: https://github.com/pirateal/MatrixFlow/actions/runs/51776721178

Passed:
- Python compilation and reference-model tests for 1, 2, and 4 layers.
- Eight-step Python demonstration for all three layer counts.
- Original one-layer RTL simulation and synthesis.
- Existing two-layer RTL simulation against its Python golden vector and synthesis.
- Parameterised RTL simulation for 1, 2, and 4 layers.
- Event back-pressure check: the state bank does not advance before ready.
- Completion barrier check: all 16, 32, or 64 processing cells report completion together.
- Eight accepted events and eight completed timesteps in each parameterised run.
- Yosys synthesis for each parameterised layer count.

## Synthesis results

Yosys 0.52 generic synthesis results from the parameterised top module:

| Layers | FP4 cells | Dot products / timestep | Active lane products / timestep | Generic cells |
|---:|---:|---:|---:|---:|
| 1 | 16 | 16 | 160 | 90,610 |
| 2 | 32 | 32 | 320 | 180,691 |
| 4 | 64 | 64 | 640 | 359,889 |

The generic cell count is close to linear with layer count in this particular implementation and synthesis flow. This is a useful structural observation, not a hardware efficiency result. These counts are not FPGA LUTs, ASIC standard cells, silicon area, timing, power, or energy measurements. They also do not show that the design is faster than a CPU or GPU.

## Exact Python-to-RTL golden-vector verification

The parameterised testbench now loads a packed expected state emitted by the Python reference model and compares the entire RTL output bus using case equality after eight timesteps. The same layer-specific initial seeds are used by both models.

GitHub Actions run: https://github.com/pirateal/MatrixFlow/actions/runs/51777087727

All three parameter values passed exact bit-for-bit comparison:

| Layers | Packed expected state (hex; highest layer on left) | Result |
|---:|---|---|
| 1 | `0000ffff77770000` | Exact match |
| 2 | `07267f777ef7f7ff7f7276f7e7fffe7f` | Exact match |
| 4 | `7777777777f7e7f777777777e770f43f7777777777fff6ff777777777777fe7a` | Exact match |

The simulation also checks the completion mask, stalls the first event under back-pressure, confirms no bank swap occurs before ready, and checks eight accepted completion events for every layer count.

## State traffic model

The Python reference counts local and cross-layer stencil values separately and reports zero external intermediate reads between timesteps. This describes the architecture's intended local-state model. It is not a measurement of memory transactions on a physical chip or a claim that all state movement is free.

Per timestep:
- 1 layer: 16 dot products, 160 active lane products.
- 2 layers: 32 dot products, 320 active lane products.
- 4 layers: 64 dot products, 640 active lane products.

## Design caveat

The parameterised design is a new scalable reference RTL implementation. Its 1/2/4-layer simulations verify its own event/barrier and recurrence operation. The separate two-layer RTL has a stronger exact Python-to-RTL golden-vector comparison. A next validation step should compare exact bit patterns between the parameterised RTL and reference model for all three configurations, not only controller completion and state evolution.

## Next engineering steps

1. Add exact parameterised Python-to-RTL golden-vector checks for 1, 2, and 4 layers.
2. Capture Yosys statistics as machine-readable CSV and add logic-depth/timing estimates.
3. Introduce a configurable cross-layer topology: cyclic, nearest-neighbour chain, and all-to-all.
4. Compare area and timing against a conventional unrolled implementation using the same FP4 dot operator.
5. Only after those checks, explore FPGA mapping and physical timing.

No PR merge or main-branch change is part of this experiment.
