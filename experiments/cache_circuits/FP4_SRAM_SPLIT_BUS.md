# MatrixFlow split SRAM bus and FPGA I/O boundary

## Motivation

The previous generic bus wrapper combined the MatrixFlow SRAM controller
logic with a Verilog `inout` / high-impedance assignment. Yosys correctly
warned that generic tri-state support is limited. FPGA fabrics normally
implement bidirectional external pins using dedicated I/O buffer primitives,
not arbitrary internal tri-state nets.

## Split-bus architecture

`matrixflow_fp4_async_sram_bus_core` now exposes three explicit data signals:

- `sram_dq_in[7:0]`: sampled external SRAM data;
- `sram_dq_out[7:0]`: controller write data;
- `sram_dq_oe`: asserted only when CE# and WE# are both active.

The core also generates address and CE#/OE#/WE# signals. It contains no
`inout`, no `Z` value, and no tri-state assignment. Its data ownership is
therefore explicit and can be synthesised independently of any FPGA vendor.

`matrixflow_fp4_async_sram_bus_wrapper` is the board-facing adapter. It
contains the only generic `inout` assignment and is the exact location to
replace with a vendor IOBUF/ALTIOBUF primitive. The surrounding MatrixFlow
FP4 computation and handshakes are unchanged.

## Verification

The standalone core test checks idle release, selected-write ownership,
selected-read input, address mapping and CE#/OE#/WE# forwarding. Generic Yosys
synthesis checks the core separately and rejects any tri-state cell or
high-impedance constant in its netlist. The existing four-bank physical-style
simulation remains the integration regression.

## Hardware status and limits

This is a vendor-neutral split-bus interface and a generic behavioural pad
adapter. It is not yet mapped to a particular FPGA's I/O primitive. A board
target, voltage standard, pin constraints, SRAM part and vendor timing flow
are required before claiming FPGA implementation or electrical correctness.


## CI validation — PASS

- Split core standalone test: PASS in synthesis workflow run
  https://github.com/pirateal/MatrixFlow/actions/runs/52273495753
- Yosys generic synthesis of split core: PASS; three generic cells and
  **zero tri-state cells** in `matrixflow_fp4_async_sram_bus_core`.
- Full single-bank physical-style bus regression: PASS
  https://github.com/pirateal/MatrixFlow/actions/runs/52273611461
- Four-bank physical-style bus regression: PASS
  https://github.com/pirateal/MatrixFlow/actions/runs/52273611394
- Four-bank guarded SRAM regression: PASS
  https://github.com/pirateal/MatrixFlow/actions/runs/52273611363

The earlier testbenches referenced the old wrapper-internal signal name
`host_drive_enable`. They now inspect the split core's `sram_dq_oe`
contract instead. The three integration workflows pass with the refactored
bus hierarchy.
