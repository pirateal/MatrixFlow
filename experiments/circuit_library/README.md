# MatrixFlow Circuit Component Library (MF-CIRCUITS-01)

A reusable circuit-description/runtime layer for MatrixFlow. Components expose named FP4 pins; circuits are assembled by connecting output pins to input pins. The graph is the circuit description, rather than a user-written instruction sequence for each design.

## Component inventory

**Digital:** 4-bit AND/OR/XOR/NAND/NOR truth-table gates, inverter, mux, 4-bit adder with carry, input source, 4-bit register, edge-triggered 4-bit counter, hexadecimal seven-segment decoder. A composable 4-bit ALU builder wires AND, OR, XOR and ADD blocks into a two-level mux tree (operation codes 0–3).

**Analog-inspired:** first-order RC low-pass with Q4 internal residue, Schmitt relaxation oscillator, diode forward-drop/rail clipper, behavioural NPN low-side switch.

## Runtime model

- External signals are FP4 words in the range 0..15.
- Each component has named input/output pins and either combinational or sequential behaviour.
- Wires connect one output to one input.
- Combinational elements are topologically ordered and propagated as a graph.
- Sequential elements sample the same pre-edge state and update together at the end of each circuit step.
- Combinational feedback loops are rejected; feedback must pass through a stateful element.
- The component truth tables are reusable circuit data. The runtime executes the graph, not a separately authored program per circuit.

This is a software execution model for the proposed FP4 circuit fabric. It does not yet prove hardware-native execution, transistor-level accuracy, or a speed advantage. Analog blocks are behavioural quantized models, not SPICE replacements.

## Test

From this directory:

    PYTHONPATH=. python3 -m unittest discover -s tests -v
    PYTHONPATH=. python3 examples/connected_controller.py

The tests exhaustively cover every FP4 input pair for five two-input gate types, inverter/mux values, all 4-bit adder operands/carry inputs, and all 16×16 operand pairs for each of the ALU’s four operations. They also test graph wiring, oscillator-counter-display integration, RC step response, transistor switching, diode clipping, and invalid graph connections.


Validation status: automated CPU runner workflow is defined in `.github/workflows/matrixflow-circuit-library.yml`.
