# MatrixFlow 2×2 SRAM-backed asynchronous FP4 fabric

This top-level network connects four asynchronous SRAM-read tiles in the
previously verified 2×2 fork/join topology. Every tile has its own 128×8 SRAM
bank containing a different FP4 truth table.

## Per-tile memory functions

| Tile | Table operation |
|---|---|
| T00 | nonlinear mix: `(a+b+((a XOR b)>>1)+1) mod 16` |
| T01 | XOR/product mix: `(a XOR b XOR ((a×b)>>2)) mod 16` |
| T10 | addition: `(a+b) mod 16` |
| T11 | multiplication: `(a×b) mod 16` |

Each local bank stores 256 four-bit outputs as 128 bytes. Input address is
`{A,B}`; the upper seven bits select the byte and the low bit chooses the
nibble.

## Network topology and completion

T00 fans out to T01 and T10. T01 and T10 feed T11. The upstream T00 request
is acknowledged only after both consumers have accepted the value. T11
propagates sink backpressure through both branches. Each tile starts its own
asynchronous SRAM read and asserts its output request only after its memory
completion input is raised.

## Exhaustive test

The testbench preloads four independent 128×8 SRAM models with the four
different truth tables. It enumerates all 65,536 combinations of the four
external FP4 values, rotates four input-arrival permutations, checks the
end-to-end arithmetic recurrence, stalls the sink for 1–7 simulation time
units, and verifies stable output and no early upstream acknowledgement.
The expected 262,144 local SRAM reads are implicit in one read per tile per
transaction.

The SRAM model uses a four-time-unit access delay to represent the completion
adapter in simulation. This is not a measured SRAM timing specification and
is not a hardware clock.

## Physical boundary

This is a CPU-hosted HDL simulation of four separate SRAM interfaces. It does
not implement on-die SRAM or demonstrate a physical 2×2 silicon array. The
external `sram_cycle_done` inputs still require device-specific timing
completion logic. Programming each local bank is validated separately by
`matrixflow_fp4_async_sram_tile_with_loader`; this network test preloads its
memory models directly.
