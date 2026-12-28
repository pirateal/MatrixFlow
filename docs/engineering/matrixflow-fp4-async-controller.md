# MatrixFlow Four-Axis FP4 Asynchronous Controller

**Status:** clock-free combinational core, four-phase handshake model, and clocked reference all pass CI; physical timing remains unmeasured.  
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


## First verification result — 2026-12-28

GitHub Actions run [52208660097](https://github.com/pirateal/MatrixFlow/actions/runs/52208660097) completed successfully.

- Exhaustive 4D FP4 simulation: **65,536 / 65,536 vectors passed**.
- Yosys generic synthesis: **208 simple Boolean cells** after `proc; opt; techmap; opt`.
  - AND: 89
  - NOT: 32
  - OR: 43
  - XOR: 44
- Yosys longest topological path: **16 logic edges** from an input bit to an output bit in this generic mapped netlist.
- No memories, sequential processes, or clocked state were inferred.

The 16-edge path is a structural depth result, not 16 clock cycles and not a time measurement. Generic cell count is not an FPGA LUT count. The circuit has passed logical verification and synthesis, but **physical latency and sustained throughput remain unmeasured**. No nanosecond or packets-per-second claim is justified yet.

One useful optimization target is visible in the path report: the longest path crosses the nonlinear FP4 transform, a cross-axis XOR, and the carry chain in the interaction addition. A next revision should test a minimized Boolean implementation of the interaction arithmetic against the current inferred adders, preserving the same truth table. We should keep both versions and compare mapped depth and cell count before choosing.


## Four-phase asynchronous handshake extension

Added a clock-free wrapper at `experiments/cache_nic/rtl/matrixflow_fp4_async_handshake.sv`.

Interface behavior:
- `in_req` is the sender's request level; the sender must hold all FP4 data and flags stable while the request is active.
- `out_valid` follows `in_req`; the combinational controller outputs are presented with the request.
- The receiving endpoint asserts `out_ack` only after it has allowed the data path to settle and captured the outputs.
- `in_ack` follows `out_ack` while `in_req` is active.
- The sender lowers `in_req`; the receiver then lowers `out_ack`, returning the channel to idle.

This is a four-phase bundled-data protocol wrapper. It contains no clock or internal state. Importantly, it delegates completion detection to the receiving endpoint: the receiver must meet the bundled-data timing contract and must not acknowledge before the slowest output is stable. The wrapper does not magically detect analog settling, and the current RTL does not include a delay line or a Muller C-element completion tree.

The testbench drives 1,000 transactions and checks request, acknowledge, return-to-zero, and idle phases. It includes explicit testbench settling/consumer delays. The resulting simulated time and derived transaction rate are protocol-model numbers only; they are **not** silicon latency, physical throughput, or a fair comparison with a clocked design.

A real hardware comparison requires:
1. A selected FPGA/ASIC target and placed-and-routed timing.
2. A safe completion mechanism (matched-delay bundled data or dual-rail completion detection) with timing constraints.
3. A clocked reference controller implementing the identical decision function.
4. Measurement of both request-to-result latency and sustained transaction rate, including handshake overhead.

Files:
- `experiments/cache_nic/rtl/matrixflow_fp4_async_handshake.sv`
- `experiments/cache_nic/rtl/tb_matrixflow_fp4_async_handshake.sv`
- `.github/workflows/matrixflow-fp4-async-handshake.yml`


## First asynchronous handshake CI result — 2026-12-28

GitHub Actions run [52208909881](https://github.com/pirateal/MatrixFlow/actions/runs/52208909881) completed successfully.

- 1,000 four-phase request/acknowledge transactions passed.
- Testbench elapsed time: 5,000 ns.
- Derived testbench model rate: 200,000,000 transactions/s.
- Yosys wrapper hierarchy: 209 generic cells total (controller core 208 plus wrapper logic).
- Core longest topological path: 16 logic edges.
- Wrapper topological path: 1 logic edge for the handshake glue.

**Interpretation:** 200 MT/s is solely the rate implied by the testbench's explicit 1 ns settling and acknowledgement intervals. It is not measured silicon throughput or a valid speedup claim. The receiver supplies the acknowledgement; the wrapper itself does not implement physical completion detection.

## Clocked reference controller

Added `experiments/cache_nic/rtl/matrixflow_fp4_clocked_controller.sv`, which reuses the exact same combinational FP4 decision core and registers the outputs on a rising clock edge. It can accept one input request each cycle after reset. The companion testbench uses a 100 MHz clock (10 ns period) and submits 1,000 transactions.

This establishes a reproducible *simulation model* comparison:
- Asynchronous testbench protocol: four-phase exchange with fixed testbench settling/ack delays.
- Clocked reference: one accepted request per 10 ns cycle, with registered outputs.

These are deliberately labelled simulation assumptions, not measured hardware characteristics. A fair physical comparison still requires a selected FPGA/ASIC target, safe asynchronous completion detection, placement/routing, and timing constraints. The next CI run will report both models and synthesize the clocked implementation so its register count and combinational path can be inspected.


## Async versus clocked reference CI result — 2026-12-28

GitHub Actions run [52209045042](https://github.com/pirateal/MatrixFlow/actions/runs/52209045042) completed successfully. Both the asynchronous handshake test and the 100 MHz clocked reference test passed 1,000 transactions each. The clocked synthesis step also completed.

Yosys generic synthesis results:

| Structure | Generic cells | Sequential bits | Longest reported path |
|---|---:|---:|---:|
| Combinational FP4 core | 208 | 0 | 16 logic edges |
| Clocked controller hierarchy | 222 | 14 flip-flops | 1 logic edge from an input to a registered output |

The clocked hierarchy consists of the same 208-cell combinational core plus 14 `$_DFF_PN0_` cells. Its reported one-edge path terminates at an output register; this is a register-boundary path report, not evidence that the entire FP4 computation is only one gate deep. The core's 16-edge path remains inside the combinational decision logic.

### Do not compare the testbench rates as hardware performance

The asynchronous testbench's 5,000 ns for 1,000 transactions implies 200 million transactions/s under its fixed simulated delays. The clocked testbench uses a 10 ns clock period, implying a 100 million requests/s model rate. These values arise from different, manually selected simulation timing assumptions. They are **not a fair physical throughput comparison**, do not establish a 2x asynchronous advantage, and say nothing about silicon propagation delay or safe completion detection.

### Engineering conclusion

The experiment has now demonstrated three separate facts:

1. The MatrixFlow four-axis FP4 decision function is exhaustively verified across all 65,536 input combinations.
2. It synthesizes as a genuinely clock-free combinational core with 208 generic Boolean cells and a 16-edge topological path.
3. A synchronous wrapper can reuse that exact core and adds 14 output flip-flops in the current reference implementation.

It has **not** demonstrated that the clock-free design is physically faster. The next meaningful milestone is target-specific FPGA mapping and timing, paired with a safe asynchronous completion mechanism (for example, properly constrained matched-delay bundled data or dual-rail completion detection). Measure request-to-result latency, sustained throughput, and resource use on the same target before drawing a performance conclusion.


## iCE40 HX8K mapping and place-and-route result — 2026-12-28

The standalone mapping workflow [52209575768](https://github.com/pirateal/MatrixFlow/actions/runs/52209575768) completed successfully using Yosys and nextpnr-ice40 for the Lattice iCE40 HX8K CT256 architecture. I/O pins were automatically placed and are unconstrained; these are architecture/tool estimates, not measurements from a physical development board.

| Result | Clock-free combinational core | Clocked reference |
|---|---:|---:|
| iCE40 logic cells (LC) | 45 | 47 |
| Routed critical path | 9.77 ns, async input to async output | 6.76 ns, async input to clock edge |
| Critical-path logic | 1.1 ns | 1.7 ns |
| Critical-path routing | 8.6 ns | 5.1 ns |
| Clocked state | none in the core | output registers in the reference |

The clocked report also shows a 3.65 ns clock-edge-to-output path. Its 100 MHz target is a timing constraint for the reference, not proof of a measured board frequency. The asynchronous path's 9.77 ns is the routed combinational estimate under this unconstrained-I/O setup; it is not a complete asynchronous transaction latency because the current receiver-controlled bundled-data handshake has no physical completion detector or matched-delay constraint.

The two critical paths have different endpoints and cannot be treated as a like-for-like latency comparison. The useful early finding is that the clock-free core fits the iCE40 architecture and uses 45 LCs versus 47 for the clocked reference hierarchy in this mapping. Next we must implement and verify a multi-node asynchronous fabric, then constrain real pins and implement a safe completion mechanism before making throughput claims.

Workflow: [MatrixFlow FP4 iCE40 Mapping](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-fp4-ice40-mapping.yml).


## Four-node asynchronous MatrixFlow fabric prototype

Added `matrixflow_fp4_async_fabric4.sv`: four independent instances of the FP4 decision controller, each receiving a different permutation of the four FP4 axes and a rotated flags vector. All four nodes share a request level and receiver acknowledgement. The fabric reduces node outputs as follows:

- grant: logical AND (all four nodes must grant)
- drop and hold: logical OR (any node can veto or request hold)
- route and lattice signature: bitwise XOR across nodes
- priority: sum modulo 16
- valid and acknowledge: all-node reduction of the four child channel signals

This is a parallel four-node coordination prototype, not yet a network of physically independent dies or machines. The shared request and acknowledgement are common control wires. The receiver still supplies the bundled-data completion decision after allowing the slowest result to settle. The current RTL does not contain matched delay, dual-rail completion detection, or a Muller C-element.

The testbench drives 1,000 deterministic transactions and checks valid propagation, output knownness, acknowledgement, and return-to-zero idle behavior. This checks the fabric's control protocol; the existing exhaustive core test remains the functional truth-table test for the FP4 node itself. The new workflow also synthesizes the four-node hierarchy and reports generic cell count and longest combinational path.

Files:
- `experiments/cache_nic/rtl/matrixflow_fp4_async_fabric4.sv`
- `experiments/cache_nic/rtl/tb_matrixflow_fp4_async_fabric4.sv`
- `.github/workflows/matrixflow-fp4-fabric4.yml`

CI result pending at time of this documentation update. No multi-node throughput or speedup claim is made until the workflow passes and the fabric is mapped with a safe completion implementation.


### Four-node fabric first CI result — 2026-12-28

GitHub Actions run [52209776812](https://github.com/pirateal/MatrixFlow/actions/runs/52209776812) passed:

- 1,000 deterministic four-phase fabric transactions completed.
- Four controller nodes asserted valid together, accepted the receiver acknowledgement, and returned to idle.
- Hierarchical Yosys synthesis reported 911 generic Boolean cells across the complete hierarchy: four 208-cell cores, four handshake wrappers, and the fabric reduction logic.
- The fabric top module's local aggregation path was 11 logic edges; each controller core's local combinational path remains 16 edges.
- No sequential cells or memories were inferred.

The 11-edge fabric-module report was produced before flattening and does not include the child controller logic in one end-to-end path. The workflow has since been updated to flatten the hierarchy before the next path report, so the full input-to-output depth can be measured. The simulation checks protocol sequencing and known outputs; it is not a physical throughput measurement or proof of safe analog completion.


### Flattened four-node fabric synthesis result — 2026-12-28

The follow-up flattened synthesis workflow [52209854783](https://github.com/pirateal/MatrixFlow/actions/runs/52209854783) also passed, including the 1,000-transaction simulation. Flattening the four controller nodes and reduction network before path analysis produced:

- **550 generic Boolean cells** total: 205 AND, 60 NOT, 100 OR, and 185 XOR.
- **19 logic edges** on the longest end-to-end combinational path from a fabric input through a node's FP4 transform/interactions and the network aggregation.
- Zero inferred memories, zero processes, and zero sequential elements.

The earlier 911-cell hierarchical statistic retained module boundaries and counted the unflattened hierarchy. The 550-cell result is the flattened, optimized network and is the more useful structural comparison. The 19-edge result is still a technology-independent logic-depth metric, not a nanosecond delay. Next map this complete fabric to the iCE40 target and measure its routed path and resource use; a safe asynchronous completion detector remains a separate required design step.


## Four-node iCE40 place-and-route result — 2026-12-28

The updated four-node fabric workflow [52210264399](https://github.com/pirateal/MatrixFlow/actions/runs/52210264399) passed simulation, flattened synthesis, and iCE40 HX8K CT256 place-and-route.

- Four-node protocol simulation: 1,000 transactions passed.
- Flattened generic synthesis: 550 Boolean cells and 19 logic edges.
- iCE40 mapping: **121 ICESTORM_LC** (1% rounded in nextpnr's device summary; 121 of 7,680 available).
- Routed asynchronous input-to-output path: **10.92 ns**.
- Critical-path estimate: **2.3 ns logic + 8.6 ns routing**.
- No clock domain is present in the combinational fabric.

I/O pins were automatically placed and unconstrained. These are nextpnr architecture estimates, not physical FPGA-board measurements. The result does not include a self-timed completion detector: the receiver still controls acknowledgement under the bundled-data assumption. The 10.92 ns data path is therefore not a complete end-to-end asynchronous transaction latency.

Evidence artifact: [fabric4 iCE40 synthesis and route reports](https://github.com/pirateal/MatrixFlow/actions/runs/52210264399).
