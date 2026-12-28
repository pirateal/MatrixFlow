# MatrixFlow 2×2 SRAM-loaded asynchronous FP4 fabric

This stage combines the programming interface and the four-tile SRAM
computation network. Four independent tiles each own one 128×8 asynchronous
SRAM bank. The system loads their truth tables first, then switches the
shared configuration-mode control to compute mode.

## Programming

The testbench reads the four-table image emitted by `fp4_lut_image.py`
(`2×2`, operations nonlinear, XOR/product, add and multiply). It writes those
exact bytes to each bank using four independent request / acknowledge pairs. All four banks are programmed in parallel, but each gets
a different table:

| Tile | Function |
|---|---|
| T00 | nonlinear mix |
| T01 | XOR/product mix |
| T10 | modular addition |
| T11 | modular multiplication |

The host holds each byte's address and data stable until all four write
acknowledgements arrive. It lowers all requests and waits for the four SRAM
interfaces to return to idle before entering compute mode.

This is 512 acknowledged SRAM byte writes in total (128 per bank).

## Computation

The four tiles form a 2×2 fork/join graph. T00 feeds T01 and T10; those two
branches feed T11. T00 waits for both consumers before returning its input
acknowledgements. T11's sink backpressure propagates through both branches.

## Exhaustive test

The testbench starts from empty SRAM models, loads the generated 512-byte
configuration image with `$readmemh`, programs all four complete truth tables
through the write bus, then tests every one of the 16⁴ = 65,536
possible external FP4 input combinations. Four input arrival permutations
and variable sink stalls are exercised. It verifies stable output, no early
upstream acknowledgement, all four return-to-zero handshakes, exactly 128
writes per bank, and exactly 65,536 reads per bank.

The SRAM model's read/write delays exist only in the simulation testbench.
They are not hardware clock cycles or characterized SRAM timing values.

## Physical-design boundary

This is an RTL simulation using behavioural SRAM models, not physical SRAM or
silicon. The design interface now contains the programming bus and computation
data path, but a real design still needs a selected SRAM component/macro,
bidirectional bus wrapper, safe completion timing adapter, voltage/temperature
timing closure, hazard/metastability analysis, and FPGA/ASIC mapping.


## Independent per-bank timing stress

The latest testbench revision assigns different read and write completion
delays to each simulated bank:

| Tile | Read completion delay | Write completion delay |
|---|---:|---:|
| T00 | 4 simulation units | 5 simulation units |
| T01 | 6 simulation units | 7 simulation units |
| T10 | 8 simulation units | 9 simulation units |
| T11 | 10 simulation units | 11 simulation units |

This deliberately prevents the four memory interfaces from appearing to
complete in lockstep. The asynchronous request/acknowledge network must wait
for each local completion and still preserve the end-to-end result and
backpressure protocol. These values are simulation-only stress parameters,
not physical SRAM access-time claims.
