# MatrixFlow asynchronous SRAM-backed FP4 read tile

This stage replaces the constant 1,024-bit truth-table parameter with an
external asynchronous SRAM read interface.

## Memory geometry

A two-input FP4 function has 256 entries, each four bits wide:
- 256 nibbles = 128 bytes
- SRAM organization: 128 × 8 bits
- Input pair index: `{left_data, top_data}`
- SRAM byte address: `pair_index[7:1]`
- Nibble select: `pair_index[0]` (low nibble for even entries, high nibble for odd)

The SRAM data output is selected to produce the FP4 result.

## Handshake and memory timing

Both input requests are joined by the same Muller C-element used in the
arithmetic tile. The joined request asserts chip-enable and output-enable for
an SRAM read. The tile does not assert its downstream request until the
external `sram_cycle_done` input indicates that the SRAM data is valid.
Upstream acknowledgements are withheld until the downstream consumer accepts
the output.

The tile deliberately does not invent an internal access delay. An ordinary
asynchronous SRAM does not generally provide a data-valid output pin; the
system must generate this completion signal using a device-specific worst-case
access-time constraint, a qualified delay/completion circuit, or a memory
interface macro. The adapter must guarantee data stability before asserting
`sram_cycle_done` and deassert completion between read cycles.

## Verification model

The testbench models a 128×8 SRAM and fills all 128 bytes with the nonlinear
FP4 function. It models a four-time-unit read-completion delay, tests all 256
input pairs, verifies byte address and nibble selection, stalls downstream
acceptance, and checks that output data remains stable.

The simulation delay is a testbench assumption only. It is not a measured
SRAM timing value and is not a clock cycle.

## Scope and limitations

This is an SRAM-interface RTL prototype plus a simulation model. It is not a
synthesized SRAM macro, writable memory controller, FPGA block-RAM mapping, or
fabricated compute-in-memory circuit. The 128×8 SRAM is an explicit external
memory contract; physical SRAM selection, write/configuration access, read
latency, timing margin, power and area remain to be engineered.
