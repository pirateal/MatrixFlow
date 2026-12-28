# MatrixFlow guarded four-bank SRAM synthesis inspection

This flow performs generic Yosys frontend synthesis on the guarded four-bank
SRAM fabric:

- local request-capture and read/write completion guards;
- four asynchronous FP4 tiles and fork/join interconnect;
- four physical-style bidirectional SRAM bus wrappers;
- one local 100MHz timing reference input for the four completion adapters.

The goal is to check whether the SystemVerilog structure can be lowered into a
generic netlist, inspect the asynchronous state elements, and verify that the
top-level still exposes four bidirectional DQ buses.

## Interpretation

The reference clock is expected and limited to the four memory-completion
adapters. There must not be a global compute-clock input to the FP4 tile
network. The external SRAMs are intentionally not inferred as internal RAM:
the output netlist should retain the memory address, DQ and CE/OE/WE interface
ports.

Yosys frontend success does not prove a specific FPGA or ASIC can implement
the asynchronous event latch safely. It does not prove timing closure,
metastability margins, area, energy, or board operation. Vendor-library
mapping and physical implementation remain separate requirements.


## Latest generic synthesis result — PASS

- Workflow: MatrixFlow Guarded SRAM Fabric Synthesis Inspection
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52272347251
- Result: **PASS**
- Yosys structural check: zero reported problems.
- Flattened top-level netlist: 210 generic cells.
- State elements: 12 `$adff`, 16 `$adffe` and four `$dlatch` cells.
- Top-level reference/clock input: exactly `ref_clk`.
- Bidirectional SRAM DQ ports: `sram_dq00`, `sram_dq01`, `sram_dq10`, `sram_dq11`.
- No internal SRAM is inferred; the memory remains an external interface.
- Artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52272347251/artifacts/18039712810

Yosys emitted a warning that its generic tri-state support is limited. The
frontend netlist check therefore verifies interface structure, not a final
physical implementation of the bidirectional DQ pins. A target FPGA/ASIC
library flow and pin-level board checks are still required.


## Split bus core validation — PASS

- Standalone split bus simulation and Yosys check: run
  https://github.com/pirateal/MatrixFlow/actions/runs/52273495753
- Core generic netlist: three cells, zero tri-state cells.
- Single-bank physical-style bus regression: run
  https://github.com/pirateal/MatrixFlow/actions/runs/52273611461 — PASS.
- Four-bank physical-style bus regression: run
  https://github.com/pirateal/MatrixFlow/actions/runs/52273611394 — PASS.
- Guarded four-bank SRAM regression: run
  https://github.com/pirateal/MatrixFlow/actions/runs/52273611363 — PASS.

The top-level board adapter still has one generic `inout` boundary and Yosys
may warn about limited generic tri-state support there. The split core itself
is free of tri-state cells. The remaining hardware task is mapping the board
adapter to a specific FPGA I/O primitive and checking the actual board's
voltage and timing constraints.
