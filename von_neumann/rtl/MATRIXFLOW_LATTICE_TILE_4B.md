# MatrixFlow 4-bit Multidimensional Lattice Tile — RTL v1

## Purpose

This is the first standalone hardware block for the MatrixFlow multidimensional
compute-fabric direction. It is deliberately separate from the 16-bit CPU so
that it can be simulated, synthesized and evaluated without changing CPU
architectural correctness.

It implements five logical cells:

    fine cell 0 ---- fine cell 1
       |                 |
       |                 |
    fine cell 2 ---- fine cell 3
          \  |  |  /
           coarse 4

The four fine cells form a 2x2 lattice. Node 4 is a coarse parent. Fine cells
exchange lateral influence and send state changes to the parent; the parent
feeds back to all four fine cells.

## Exact arithmetic contract

The four-bit values are **symbolic bit-set states from 0 through 15**. They
are not IEEE FP4 floating-point values and are not signed INT4 quantized
weights.

For node v, define the XOR of its connected neighbours as:

    m_v = XOR(s_u for u in N(v))

The lookup input and transition are:

    i_v = drive_v XOR m_v XOR node_id
    s_v(next) = s_v(current) OR S(i_v)

where drive_v is the injected four-bit event value, S is the documented
16-entry nonlinear substitution table, and OR is bitwise OR.

This transition is monotonic: no state bit can clear between resets. Each
node can therefore change at most four times. A state change schedules only
its connected neighbours. The finite five-node graph must reach quiescence
within a small bounded number of updates. This first version tests event
propagation and nonlinear local logic; it is not yet a signed numeric neural
operator.

The lookup table is the PRESENT 4-bit substitution permutation, used solely
as a deterministic nonlinear function, not as a cryptographic block.

## Event protocol

- in_valid/in_ready inject a drive into one of five nodes.
- The internal work mask stores at most one pending event per node and
  suppresses duplicate schedules.
- One lowest-ID pending node is evaluated per clock edge.
- A changed node schedules its lateral and/or coarse/fine neighbours.
- out_valid/out_ready reports changed-node snapshots to an external fabric.
- The first selected output is locked while out_ready is low.
- If a cell changes again while its earlier snapshot is pending, the old
  snapshot remains stable; after it is accepted, one refreshed snapshot is
  emitted with the latest state.
- Reset clears cell state, work events, notification state and counters.

This RTL uses a clocked ready/valid interface as a verification scaffold.
It is **not** a physical clockless circuit. A later asynchronous variant must
replace clocked state elements with a defined request/acknowledge protocol
and separately verify hazards, metastability boundaries, arbitration,
deadlock, livelock and completion detection.

## Verification

The file
experiments/von_neumann/matrixflow_lattice_tile_reference.py is an
independent Python scheduler and transition model.

Run:

    python -m unittest discover -s experiments/von_neumann -p "test_matrixflow_lattice_tile_reference.py" -v
    python experiments/von_neumann/verify_matrixflow_lattice_tile.py

The second command compiles the synthesizable RTL with Icarus Verilog and
compares all five injection nodes × all 16 possible input values (80 exact
final-state and update-count comparisons) against the Python model. The
testbench also checks monotonicity, coarse/fine feedback, output stability
under back-pressure and refreshed notifications.

The GitHub Actions workflow additionally runs a generic Yosys synthesis and
structural check. Generic synthesis statistics are not an FPGA fit, placed
timing, power, energy or silicon result.

## Boundaries and next gates

1. Add parameterized tile dimensions and coordinate-based link generation.
2. Add signed numeric/INT4 and separately specified FP4 arithmetic as
   independent datapaths; do not overload this symbolic state algebra.
3. Compare deterministic event-driven processing with a synchronous
   full-sweep reference at matched final state.
4. Add explicit counters for queue activity, neighbour messages and
   state traffic; then test larger tile meshes.
5. Replace the clocked interface with a separately verified asynchronous
   handshake implementation only after this tile is stable.
6. Integrate it as an accelerator beside the CPU, not by weakening or
   changing the CPU's instruction-level correctness contract.

No throughput, energy, area or speed advantage is claimed by this v1 tile.
