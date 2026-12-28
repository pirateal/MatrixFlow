# MatrixFlow Four-Axis FP4 Asynchronous Controller

**Status:** first clock-free combinational controller prototype committed; CI verification pending.  
**Branch:** `matrixflow-cache-hunter-v1`

## Objective

Test whether MatrixFlow FP4 multidimensional logic can implement a controller decision path without a clock input, state register, or edge-triggered operation. This first prototype is a combinational decision circuit. It is deliberately small enough to exhaustively test its four FP4 input dimensions.

This is not a claim that a CPU server has become clockless. The server CPU and its memory system remain clocked. The RTL block itself has no clock port and computes its outputs from the current input levels after combinational propagation delay.

## Four-axis FP4 controller

Inputs are four independent FP4 axes:

- `opcode[3:0]`
- `traffic_class[3:0]`
- `qos[3:0]`
- `congestion[3:0]`

A four-bit `flags` field supplies request policy bits. Each FP4 axis passes through the same nonlinear map:

`f(x) = (x*x + 3*x + 5) mod 16`

The transformed axes are combined through rotated cross-axis terms, XOR interactions, and modulo-16 addition/subtraction. The controller produces route, priority, and a four-bit lattice signature. Independent policy terms produce grant, drop, and hold-request outputs.

The cross-axis computation is a small 4D interaction core: each transformed dimension affects more than one output term. It is not a full general-purpose tensor processor, and the current mapping is a testable seed for further MatrixFlow structures.

## Clock and handshake semantics

The module has no clock port, sequential block, or internal state. For a stable input vector, its outputs settle through combinational logic; no clock edge is required to make a decision.

The `grant`, `drop`, and `hold_req` signals are level outputs, not a registered ready/valid handshake. A larger asynchronous controller will need an explicit request/acknowledge protocol, hazard handling, and a defined method for ensuring that inputs remain stable while outputs settle. A combinational block cannot remember that it accepted a request.

## Verification

The SystemVerilog testbench iterates all 65,536 combinations of the four FP4 dimensions (16^4). It varies request-valid and flags deterministically and compares every output with an independent arithmetic reference implementation of the FP4 mapping and interaction equations.

The GitHub Actions workflow:
1. Installs Icarus Verilog and Yosys.
2. Runs the exhaustive simulation.
3. Synthesizes the module to generic logic.
4. Runs Yosys `ltp -noff` to report the longest topological combinational path.

## What the measurements mean

- **Exhaustive simulation:** verifies functional behavior for all 4D FP4 input combinations under the tested flag/request patterns.
- **Generic cell statistics:** give a technology-independent structural estimate, not FPGA LUT count or ASIC area.
- **Longest topological path:** reports logic depth in the synthesized generic netlist. It is not a delay in nanoseconds.
- **Physical latency and throughput:** not yet established. These require a target FPGA/ASIC cell library, placement/routing, and timing analysis. For an asynchronous interface, the sustained transaction rate also depends on the handshake protocol and the slowest path.

A clock-free combinational path may avoid waiting for a clock edge, but it does not have zero propagation delay. Nor does it automatically outperform a pipelined synchronous controller. A synchronous design may achieve higher throughput by overlapping operations across stages. We will compare both fairly once the asynchronous circuit has a defined request/acknowledge wrapper and a target timing model.

## Next experiments

1. Verify the exhaustive simulation and inspect the Yosys path-depth report.
2. Add a conventional registered reference controller implementing exactly the same equations; compare logic area and timing under the same target library.
3. Add a bundled-data asynchronous request/acknowledge wrapper with stable-data requirements and explicit completion detection. Keep the combinational FP4 core clock-free.
4. Map both variants to a selected FPGA family and obtain place-and-route timing, resource use, and measured transaction rate.
5. Extend the lattice from four FP4 axes to configurable multidimensional interaction layers only after the small controller has repeatable results.

## Files

- `experiments/cache_nic/rtl/matrixflow_fp4_async_controller.sv`
- `experiments/cache_nic/rtl/tb_matrixflow_fp4_async_controller.sv`
- `.github/workflows/matrixflow-fp4-async-controller.yml`
