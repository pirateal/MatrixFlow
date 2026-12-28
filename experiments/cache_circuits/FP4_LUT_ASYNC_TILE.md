# MatrixFlow FP4 truth-table tile

This tile stores its computational definition as a 1,024-bit truth-table image:
256 input pairs × 4 bits per FP4 result = 1,024 bits (128 bytes).

The two FP4 inputs form an 8-bit table address. The addressed four-bit result
is selected combinationally, then transferred through the same Muller
C-element request/acknowledge protocol as the arithmetic tile. There is no
clock input or clock edge on the lookup data path.

## Test

The testbench instantiates two copies with different table images:
- nonlinear mix: `(a + b + ((a XOR b) >> 1) + 1) mod 16`
- XOR/product mix: `(a XOR b XOR ((a × b) >> 2)) mod 16`

It tests all 256 input pairs, checks both independent outputs against arithmetic
references, stalls both sinks for 1–5 time units, checks output stability, and
ensures neither instance acknowledges upstream until its sink accepts the data.

## Memory and cache interpretation

The 1,024-bit parameter is a preloaded logic image. In a generic synthesis flow
it may become mux/Boolean logic; it is **not** proof of an inferred SRAM macro
or a modified CPU cache. The hardware target is a dedicated local memory bank
or asynchronous-read SRAM macro whose contents define the tile's operation.
Configuration would be written by a host/controller before execution; the
FP4 lookup and handshake data path itself remains event-driven.

A physical SRAM implementation must be checked for read latency, read-during-
write behaviour, bitline loading, area, energy, and whether its output timing
is compatible with the local asynchronous handshake.
