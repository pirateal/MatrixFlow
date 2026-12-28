# MatrixFlow asynchronous SRAM FP4 tile with configuration loader

This module time-multiplexes one external 128×8 asynchronous SRAM between a
configuration phase and a compute phase.

## Programming phase

With `config_mode=1`, each `config_write_req` starts one SRAM byte write.
The host holds address and data stable until `config_write_ack` is asserted.
The external SRAM timing adapter asserts `sram_cycle_done` only after the
write cycle has met the memory's required pulse width and hold time. The host
then lowers request, waits for acknowledgement to return low, and starts the
next byte.

A complete FP4 two-input truth table is 128 bytes and therefore requires
128 acknowledged write transactions.

## Compute phase

After all writes finish and the SRAM returns to idle, the system switches
`config_mode` low. Each pair of four-bit inputs forms an eight-bit entry
index. The high seven bits select one of 128 SRAM bytes; the low bit selects
the output nibble. The tile asserts `out_req` only after the external
`sram_cycle_done` indicates that read data is valid.

## Arbitration and phase rule

This first version does not contain a simultaneous read/write arbiter. The
system must only change `config_mode` while the SRAM is idle and must not
overlap configuration writes with active compute transactions. This explicit
phase separation avoids an unsafe combinational race between a write and a
read on a single-port memory.

## Verification

The testbench writes all 128 bytes of the nonlinear truth table through the
configuration handshake, then switches to compute mode and reads all 256
input pairs back through the SRAM interface. It checks write/read controls,
addresses, nibble selection, delayed completion, variable downstream stalls,
and four-phase return-to-zero handshakes.

The testbench's four- and five-time-unit delays are simulation parameters, not
hardware clock cycles or measured device access times.

## Physical design boundary

The RTL is an interface/controller prototype, not a particular SRAM macro.
The split `sram_din`/`sram_dout` pins abstract the bidirectional data bus of
many physical SRAM components. A board/ASIC wrapper must resolve bus direction,
select an actual SRAM device, and provide a completion adapter that meets its
worst-case timing over voltage, temperature and process. No SRAM chip, FPGA
mapping, hazard-free routing, energy or throughput has yet been demonstrated.
