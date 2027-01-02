# MatrixFlow Universal Fabric v1 — CPU-only exploration

This experiment tests whether the existing FP4/LUT2 idea can serve as a
reusable software-defined digital circuit fabric.

## What is implemented

- A LUT2 node stores a 4-bit truth-table descriptor and implements one of all
  16 possible two-input Boolean functions.
- Named wires connect LUT2 nodes into a directed combinational circuit.
- A change-propagation event queue evaluates only nodes reached by input or
  upstream output events.
- The circuit description can be reconfigured by replacing selected LUT
  descriptors without replacing the evaluator.
- Placement coordinates can describe flat or multidimensional layouts while
  preserving the same logical network.
- Full-adder and parameterised ripple-adder circuits are composed from LUT2
  primitives.

## Run on CPU

From this directory:

```bash
python -m unittest -v
python run_demo.py
```

No GPU, CUDA, FPGA, or third-party Python dependency is required.

## Semantics and limitations

This v1 is a combinational directed-acyclic-graph fabric. It has no global
logical clock: evaluation is driven by input/output change events and stops
when the event queue is empty. Cyclic feedback is rejected explicitly rather
than being given ambiguous semantics. Stateful elements, explicit state
commit boundaries, arbitration, and oscillation/stability analysis are future
experiments.

Coordinates are metadata only. They do not establish that nodes occupy CPU
cache lines, that a particular cache level is used, or that the layout improves
performance. Likewise, the Python event engine is a functional reference
model, not a claim of FPGA-equivalent physical parallelism.

## Questions this experiment can answer

1. Can a common evaluator construct multiple circuits from a compact LUT2
   primitive library?
2. Can reconfiguration change circuit behaviour without changing the engine?
3. Can the same logical circuit be represented under alternate placements?
4. Can exhaustive tests establish equivalence for small complete devices?

## Next measurements

A native C implementation should compare:
- direct scalar evaluation,
- event-driven sparse propagation,
- topologically scheduled evaluation,
- packed LUT descriptors,
- flat versus multidimensional ordering,
- fused versus materialised intermediate signals.

Measure wall time, allocations, descriptor bytes, working-set size, and cache
misses where hardware performance counters are available. Do not infer cache
residency from array size alone.
