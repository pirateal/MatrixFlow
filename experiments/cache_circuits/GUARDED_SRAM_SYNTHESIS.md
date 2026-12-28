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
