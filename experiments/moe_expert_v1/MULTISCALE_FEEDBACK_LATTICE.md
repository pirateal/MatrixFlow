# Multiscale Recurrent Feedback Lattice

## Why this experiment exists

The first clockless hyperlattice used one N-dimensional grid. This experiment
adds a second structural idea: the grid is a **pyramid of coupled dimensions**.
Fine cells compute local detail, coarse cells combine broader context, and
coarse state is fed back down into fine cells. The network is recurrent both
within each scale and between scales.

It is deliberately not a symmetric 2D matrix. A 3D example with base shape
(8, 8, 4) creates successively coarser levels (4, 4, 2) and (2, 2, 1).
Each coordinate carries a feature vector.

## Connectivity

Three directed relation types are used:

1. **Lateral:** neighbours along each axis; optional diagonal edges couple
   two axes in one hop.
2. **Fine to coarse:** every fine cell contributes to its parent cell at the
   next level.
3. **Coarse to fine:** each parent sends feedback to its child cells.

These links create cycles. A signal can move laterally, aggregate upward,
change at a coarse scale, and then return to a different fine-scale region
through recurrent lateral paths.

## Nonlinear gated state update

For node v, incoming transformed states are separated by relation:

```
L_v = drive_v + bias_v + sum(lateral_u @ W_lateral)
U_v = sum(fine_u @ W_fine_to_coarse)
D_v = sum(coarse_u @ W_coarse_to_fine)
candidate_v = tanh(L_v + U_v + D_v)
gate_v = sigmoid(sum(incoming_u @ G_relation) + old_v @ G_lateral)
target_v = gate_v * candidate_v + (1 - gate_v) * old_v
state_v <- old_v + relaxation * (target_v - old_v)
```

The gate controls how much new evidence replaces the existing local state.
Separate transforms are shared by relation type, rather than storing a dense
matrix for every edge. This is a parameter-sharing hypothesis to test, not a
claim that shared transforms are optimal.

## Event-driven scheduling

The event queue schedules a node when its predecessor changes by more than a
threshold. A node already queued is not duplicated. The queue stops when it
drains or the event budget is exhausted. The latter is explicitly reported.

This avoids a global software sweep, but does not guarantee less computation.
Dense recurrent activity can schedule most nodes repeatedly. A software event
queue is also not a physical clockless circuit. Hardware would require local
handshakes, completion detection, arbitration, and hazard/metastability
analysis.

## Tests and measurements

Run from this directory:

```bash
python -m unittest -v test_multiscale_feedback_lattice.py
python benchmark_multiscale_feedback_lattice.py --shape 4,4,4 --width 4 --levels 3
```

The benchmark reports topology, event count, queue high-water mark, convergence,
state/transform storage estimates, and CPU event-run time. It does not claim
speedup against dense GEMM or a synchronous implementation. The next fair
comparison should add a mathematically matched full-sweep reference, then
compare final-state error, node evaluations, bytes moved, and wall time.

## Next research questions

- Does coarse feedback improve sequence recall or associative memory versus
  a same-parameter single-scale recurrent lattice?
- Can the event threshold skip work while preserving task accuracy?
- Which topology is useful: axis-only, diagonal, hexagonal-like projections,
  or learned sparse cross-dimensional links?
- Can a tile-local implementation keep neighbour state and transforms in CPU
  cache, then map the same relation types to CUDA shared memory?
- Can the feature planes use FP4 symbols or packed INT4 without confusing
  finite-field arithmetic with ordinary floating-point neural computation?

## Limitations

- CPU PyTorch reference only; no GPU measurements are included.
- The current edge scheduler uses Python lists and per-edge tensor operations.
  It is a correctness and architecture probe, not an optimized kernel.
- State dynamics depend on seed, topology, relaxation, and threshold.
  Convergence is measured by queue exhaustion under the threshold rule, not
  by a formal proof of a unique fixed point.
- State/transform byte estimates exclude Python objects, edge lists, queue
  storage, and allocator overhead.
