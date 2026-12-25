# MatrixFlow Recurrent FP4 Neural-Logic Demonstrator

## Purpose

This experiment tests a small but concrete MatrixFlow computation pattern:
a 4x4 lattice of FP4 processing elements repeatedly transforms its own
state. The CPU/software host conceptually loads the initial 16-cell state
once and reads the final state once. Intermediate state remains local to
the lattice model.

This is a software reference demonstrator. It is not yet a hardware
implementation, benchmark claim, or proof of speedup.

## Computation

Each of the 16 cells executes one 16-lane E2M1 FP4 dot product per step.
Five lanes contain the cell centre and its left, right, upper, and lower
neighbours. The remaining eleven lanes are zero. The signed directional
weights are:

- centre: +1.0
- left: -0.5
- right: +0.5
- up: -0.5
- down: +0.5

Out-of-grid neighbours use the centre value (clamped boundary). Each cell
reads from the complete old-state bank and writes its result to the new-state
bank. The bank swap occurs only after the entire step has been computed.
The dot-product output is rounded to E2M1 FP4 and becomes the next step's
state, so quantisation and saturation are part of the nonlinear recurrence.

## What the CPU tests establish

- The lattice contains 16 deterministic FP4 state cells.
- Each step executes 16 dot products and 256 lane slots, of which 80 are
  active products.
- All cells read the previous bank; no cell observes a partially updated
  neighbour.
- The software reference performs zero external state reads or writes
  between steps.
- Repeated runs with the same seed produce identical results.
- Invalid state shapes, codes, and step counts are rejected.

## Next hardware stage

Map one cell to the existing `matrixflow_fp4_dot16_e2m1` RTL, then build a
4x4 banked recurrent fabric with an explicit all-cells-done event before
bank swap. Compare RTL output against this Python model for every step.
Only after that should we measure CPU launch count, shared-RAM traffic,
fabric cycles, synthesis area, and FPGA timing.

## Run

```bash
python experiments/von_neumann/matrixflow_neural_logic.py --steps 8
python -m unittest discover -s experiments/von_neumann -p 'test_matrixflow_neural_logic.py' -v
```
