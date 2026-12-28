# MF-02 — MatrixFlow Integrated Circuit Fabric

## Purpose

Test FP4 (0..15) as a circuit signal/state alphabet rather than only a numeric storage format. Build independent circuit modules and connect them through explicit ports/buses.

This is a discrete software circuit model. It does not claim transistor-level SPICE accuracy or physical integrated-circuit fabrication.

## Circuit experiments in this first slice

### Digital
- 4-bit bitwise AND, OR, XOR, inverter and multiplexer.
- Exhaustive 4-bit ripple-carry adder (all 256 operand pairs).
- Full-adder truth table.
- Four-bit counter and hexadecimal seven-segment decoder.

### Analog-inspired, quantized
- First-order RC low-pass filter with a Q4 internal accumulator and FP4 output.
- Schmitt-trigger relaxation oscillator with a quantized capacitor state.
- Oscillator output drives a counter through a named clock bus.
- Counter drives a display decoder through a separate data bus.
- Capacitor voltage is exported on an analog-state bus.

## Run locally

    python3 experiments/mf02_integrated_circuit_fabric/mf02_circuit_fabric.py

## Expected validation

The test exhaustively checks digital primitive truth tables and all 4-bit adder inputs. It checks that the RC step response is monotonic and that the oscillator-to-counter-to-decoder system communicates across module boundaries.

## Interpretation and limits

- FP4 node values represent 16 discrete signal/state levels.
- The RC filter retains fractional residue internally; its exposed circuit signal is quantized to FP4.
- The relaxation oscillator is a behavioural discrete-time model, not a component-accurate 555 timer or transistor circuit.
- This experiment validates module composition and deterministic signal exchange, not speed or analog fidelity.

## Next experiments

1. Add a transistor switch model with explicit cutoff/active/saturation regions mapped onto FP4 states.
2. Compose a common-emitter amplifier and compare gain/clip behaviour against a floating-point reference.
3. Add R, C and diode network solvers with a clearly specified quantization/error budget.
4. Build a 4-bit ALU from the gate modules and register banks.
5. Benchmark packed bit-sliced execution against scalar C++ and conventional Boolean logic.
