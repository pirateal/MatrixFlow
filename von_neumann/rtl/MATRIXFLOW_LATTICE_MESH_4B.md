# MatrixFlow Parameterized 4-bit Lattice Mesh

## Purpose

`matrixflow_lattice_mesh_4b` generalizes the five-node 2x2-plus-parent prototype to a rectangular
GRID_W × GRID_H fine-cell mesh plus one coarse parent. It keeps the same
local nonlinear transition and event protocol, but generates link topology
from coordinates rather than enumerating five fixed node IDs.

The module remains separate from the 16-bit CPU.

## Geometry and node numbering

Fine-cell IDs are row-major:

    id(x,y) = y * GRID_W + x
    parent = GRID_W * GRID_H
    node_count = GRID_W * GRID_H + 1

Every fine cell links to its in-bounds cardinal neighbours and the coarse
parent. The parent links to every fine cell. The first RTL version is limited
to 15 fine cells plus the parent because the four-bit lookup includes the
node ID nibble.

Examples:

    GRID_W=2, GRID_H=2: 4 fine cells + parent = 5 nodes
    GRID_W=3, GRID_H=2: 6 fine cells + parent = 7 nodes
    GRID_W=1, GRID_H=4: 4 fine cells + parent = 5 nodes
    GRID_W=4, GRID_H=3: 12 fine cells + parent = 13 nodes

The rectangular geometry is intentional: the topology does not require
symmetric or cubic dimensions.

## Cell update contract

Values are four-bit symbolic bit-set states, not IEEE FP4 or signed INT4.

For node v:

    neighbour_mix = XOR(state[u] for u in links(v))
    lookup_index  = drive[v] XOR neighbour_mix XOR node_id[v]
    next_state    = state[v] OR SBOX[lookup_index]

A change schedules only that node's linked neighbours. The bitwise-OR state
transition is monotonic, so each node's four state bits can only be set, never
cleared, between resets. This bounds the number of state changes and makes
quiescence directly testable.

## Protocol

- One event is injected through `in_valid/in_ready`.
- The lowest pending node ID is selected deterministically.
- A node is evaluated once per scheduled event; duplicate pending work for a
  node is coalesced in a bitmap.
- Each changed state generates an output snapshot through
  `out_valid/out_ready`.
- The selected output node and payload remain stable while the receiver is
  stalled. A later state change is represented by a refreshed notification
  after the older snapshot is acknowledged.
- The module is clocked. It is not a physical asynchronous/clockless circuit.

## CPU-only validation

Run the independent model tests:

    python -m unittest discover -s experiments/von_neumann -p "test_matrixflow_lattice_mesh_reference.py" -v

Run exact RTL/Python differential validation:

    python experiments/von_neumann/verify_matrixflow_lattice_mesh.py

The validation builds three geometries (2×2, 3×2 and 4×3), then tests every
valid injection node with all 16 four-bit drive values. That is 400 exact
differential injections across the three geometries. It checks exact final state
and exact work-update count against the independent Python scheduler. It also
checks an invalid node ID and verifies output stability under back-pressure.

The GitHub Actions workflow runs the fixed tile suite, the parameterized mesh
suite, and Yosys synthesis/structural checks for both modules.

## Hardware interpretation and limits

This implementation is an event-scheduled synchronous RTL model. It is a
first circuit-level representation of neighbour-driven multidimensional
logic, not evidence of a globally clockless computer. The work bitmap is a
compact event coalescer; the output interface is a ready/valid transaction
channel.

No area, delay, frequency, throughput, energy, or power advantage is claimed.
Generic Yosys synthesis confirms elaboration and structural consistency only.
It is not a target-specific FPGA fit or a placed-and-routed ASIC result.

## Next engineering steps

1. Sweep further rectangular and non-cubic mesh geometries within the node
   limit; measure queue updates and notification traffic.
2. Add a larger event-buffer architecture rather than one pending bit per
   node if the target needs multiple outstanding events per cell.
3. Introduce separate numeric FP4 and signed-INT4 datapaths with explicitly
   defined formats and arithmetic; do not reinterpret symbolic bit-set values.
4. Compare event processing against synchronous sweeps at matched final-state
   error and report total work, traffic, convergence, and measured latency.
5. Implement a separate asynchronous request/acknowledge experiment and
   verify reset, arbitration, metastability boundaries, deadlock and
   completion detection before claiming clockless operation.
