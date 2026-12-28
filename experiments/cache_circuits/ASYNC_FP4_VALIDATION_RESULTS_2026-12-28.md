# MatrixFlow asynchronous FP4 RTL validation results — 2026-12-28

Branch: `matrixflow-three-architecture-lab`

## Single-tile RTL

- Workflow: MatrixFlow Asynchronous FP4 RTL
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52258876226
- Tested commit: `49179a4e53b82f053051d12e0f87d12fbb326ef3`
- Result: **PASS**
- Simulator: Icarus Verilog 12.0 on Ubuntu 24.04
- Exhaustive input pairs: 256 (all 16 × 16 FP4 combinations)
- Handshake: four-phase request/acknowledge, with alternate input arrival order
- Result line: `PASS: 256 FP4 input pairs; asynchronous four-phase handshake; no clock`

## 2×2 interconnected RTL array

- Workflow: MatrixFlow 2x2 Asynchronous FP4 Array
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52258882892
- Tested commit: `7100d4a4bbbe13c95ddcf043d53ddbbbdfac00a3`
- Result: **PASS**
- Simulator: Icarus Verilog 12.0 on Ubuntu 24.04
- Exhaustive boundary combinations: 65,536 (all 16⁴ input combinations)
- Input arrival: four staggered arrival permutations
- Protocol checks: fork/join acknowledgement, downstream sink backpressure, return-to-zero completion, watchdog
- Result line: `PASS: 65536 boundary combinations; 4-tile asynchronous network; fork/join backpressure; no clock`

## 32×32 software event model

- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52258770014
- Computation and reference validation: **PASS**
- Trials: 128
- Tile firings: 131,072
- Input events: 262,144
- Maximum event-queue occupancy: 64
- Estimated tile-state storage: 6,144 bytes
- Aggregate checksum: `9f6c82cfec581682`
- The workflow's artifact-upload step failed because its artifact name contained a literal backslash. The artifact-name expression was corrected in a subsequent commit; the computation and its correctness assertions had already passed.

## What is demonstrated

1. A single FP4 tile can be described and simulated with a Muller C-element and no global clock input.
2. Four such tiles can form a fixed 2×2 acyclic dataflow network.
3. The fan-out from T00 waits for acknowledgement from both downstream consumers before acknowledging upstream input.
4. Backpressure from the sink propagates through the network, and the four-phase return-to-zero handshake completes for every tested boundary combination.
5. The 32×32 CPU-hosted event model produces the same outputs as its separate topological reference over 128 deterministic trials.

## What is not yet demonstrated

- This is RTL simulation, not a fabricated chip or a measured FPGA implementation.
- No silicon timing, energy, area, metastability immunity, or hazard-free routing result is claimed.
- A successful simulation does not prove that an FPGA synthesis flow preserves the intended asynchronous Muller C-element.
- Ordinary CPU caches remain clocked SRAM and do not autonomously execute these operations.
- The current design uses combinational FP4 arithmetic around an asynchronous handshake; it is not yet a programmable SRAM-resident logic fabric.

## Next engineering gates

1. Run synthesis inspection for the C-element and identify a target FPGA family with supported asynchronous primitives or latch resources.
2. Build a 4×4 array with explicit fork/join handling and bounded buffering.
3. Add a repeated transaction stream to test throughput, bubbles, and backpressure under load.
4. Introduce local SRAM-backed configuration/state only after the asynchronous network protocol is stable.
5. Compare the asynchronous implementation with a clocked baseline for area, maximum throughput, energy, and correctness.


## Event-model workflow rerun

- Corrected workflow run: https://github.com/pirateal/MatrixFlow/actions/runs/52258936312
- Tested commit: `d457a548ae239a520958d301d87ba52d994ebe31`
- Result: **workflow PASS**, including the artifact upload.
- This confirms the earlier failure was limited to the escaped artifact-name expression; the event-model validation itself had already passed.


## Generic synthesis inspection

- Workflow: MatrixFlow Asynchronous FP4 Synthesis Inspection
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52259232870
- Result: **PASS**
- Tool: Yosys 0.33 on Ubuntu 24.04
- Top-level 2×2 generic netlist: 41 cells, 120 wires, 231 wire bits
- Inferred state: exactly 4 `$dlatch` cells, one per tile
- Edge-triggered storage: none
- Clock/clk top-level ports: none
- Yosys structural check: 0 problems
- Artifact: [synthesis log and JSON netlist](https://github.com/pirateal/MatrixFlow/actions/runs/52259232870/artifacts/18033649315)

This verifies that the generic Yosys flow preserves the four C-element state holders
as latches and does not introduce clocked flip-flops at this stage. It is not a
technology-mapped FPGA/ASIC result and does not establish safe physical routing,
metastability margins, power or maximum operating rate.


## Extended backpressure stress rerun

- Workflow: MatrixFlow 2x2 Asynchronous FP4 Array
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52259348459
- Tested commit: `71299321ec15d6fc341376f73ff22f0a9e321180`
- Result: **PASS**
- All 65,536 boundary combinations passed again.
- Sink stall: 1–7 simulation time units varied by transaction.
- During every stall, the final request and output remained stable, and all four upstream boundary acknowledgements remained deasserted until sink acceptance.
- Full four-phase return-to-zero handshake passed after acceptance.
