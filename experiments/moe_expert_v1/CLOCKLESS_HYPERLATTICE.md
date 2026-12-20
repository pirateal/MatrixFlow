# Clockless Multidimensional Recurrent Hyperlattice

## Purpose

This experiment combines multidimensional matrix geometry, nonlinear state
transitions, cross-dimensional links, and recurrent feedback in one executable
CPU reference. It explores a scheduling model different from a conventional
layer-by-layer neural network.

The structure is an N-dimensional lattice. Each coordinate stores a vector
state. Directed edges connect nearest neighbours along each axis and, when
enabled, diagonal neighbours that change two coordinates at once. Every edge
has its own linear transform. Incoming transformed states are combined,
passed through a nonlinear activation, and fed back into the node.

## Local event scheduling instead of a global clock

There is no simulated global clock or fixed layer sweep. An event queue holds
nodes that need evaluation. When a node changes by more than the configured
threshold, only its outgoing neighbours are scheduled. A node already in the
queue is not duplicated. The queue drains when no pending node has a
significant update.

This is an event-driven software model, not a transistor-level asynchronous
circuit. A physical implementation would need local request/acknowledge
handshakes, completion detection, hazard-free state elements, and an explicit
deadlock/livelock strategy. Event counts are node evaluations, not clock cycles
and must not be presented as equivalent hardware operations.

## State equation

For node v:

candidate_v = tanh(drive_v + bias_v + sum_u(state_u @ W[u,v]))

state_v <- state_v + relaxation * (candidate_v - state_v)

The graph includes cycles, so information can revisit earlier regions. The
relaxation parameter damps recurrent updates. The threshold controls when a
change causes downstream events. A hard event budget makes non-convergence
observable instead of allowing an infinite simulation.

## Multidimensional coupling

For shape (D0, D1, ..., Dn), each lattice coordinate is a node. Connections
include axis-neighbour edges in both directions, diagonal cross-axis edges
that couple two dimensions directly, and directed cycles that permit feedback.

The node vector width is a feature plane. This yields a tensor-shaped
recurrent fabric rather than a simple 2D symmetric matrix. It is a first
topology, not a claim that this one stencil is optimal.

## What to measure next

1. Event count and queue depth versus synchronous full-sweep updates.
2. Convergence rate and residual error over relaxation/threshold sweeps.
3. Useful output quality on a small sequence-memory or associative-recall task.
4. Scaling across 2D/3D/4D shapes and varying node-vector width.
5. Memory traffic, edge-weight reuse, and CPU cache locality.
6. A fused CPU kernel, then a CUDA implementation, then an asynchronous
   hardware mapping using local handshakes.

## Interpretation and limitations

- No speedup is claimed. This implementation uses Python scheduling and
  PyTorch operations; scheduler overhead is expected to dominate at small sizes.
- Asynchronous event count is not automatically less work than a synchronous
  network. It is useful only if sparse changes avoid enough recomputation.
- Recurrent nonlinear systems can oscillate or settle into different states.
  Damping, threshold, topology, and event budget are explicit controls.
- A true clockless circuit is not achieved by removing a software loop. The
  physical design must solve timing, metastability, hazards, arbitration,
  and completion detection locally.

## Run

From this directory:

    python -m unittest -v test_clockless_hyperlattice.py

The module has no dependency beyond the PyTorch already used by the MatrixFlow
CPU experiments.
