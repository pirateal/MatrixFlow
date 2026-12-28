# MatrixFlow 2×2 SRAM-loaded array with four bidirectional SRAM buses

This top-level connects the programmable four-tile asynchronous FP4 array to
four separate physical-style SRAM interfaces. Each SRAM has a single
bidirectional eight-bit DQ bus, a 19-bit address, and active-low CE/OE/WE
control signals.

## Architecture

- Each MatrixFlow tile uses a 128-byte FP4 truth table.
- Each SRAM bank is mapped into addresses 0–127 of a 512K×8 address space.
- A local wrapper maps the tile's seven-bit address to A[6:0] and ties
  A[18:7] low.
- During configuration writes, the controller drives DQ.
- During computation reads, the controller releases DQ and the SRAM drives it.
- During idle, both sides release DQ to high impedance.
- Each SRAM has an independent external completion input. The wrapper does
  not invent read timing or a global clock.

## End-to-end test

The workflow generates one 512-byte four-function image with the MatrixFlow
packer, verifies the binary and readmemh representations are identical,
then loads all four banks through the four physical-style DQ buses.

The test executes every 16⁴ = 65,536 external input combination. It checks:
- 512 total acknowledged byte writes (128 per bank).
- 65,536 reads per bank, 262,144 reads total.
- Correct nonlinear, XOR/product, addition and multiplication recurrence.
- Host-only DQ drive during writes.
- SRAM-only DQ drive during reads.
- High impedance on all four buses after every transaction.
- Four-phase handshakes, fork/join backpressure and variable sink stalls.
- Different read/write completion delays on the four independent SRAM models.

The simulation uses 10/12, 12/14, 14/16 and 16/18 simulation-time-unit
read/write delays for the four banks. Those are stress parameters for the RTL
protocol, not SRAM datasheet timing claims.

## What this demonstrates

It verifies the digital interface contract for a four-bank programmable
asynchronous FP4 network, including resolved tri-state bus direction. It
still uses behavioural SRAM models and testbench completion inputs. No
physical SRAM component, PCB, completion adapter or chip has been exercised.

The next hardware task is to select a specific SRAM and design/measure a
worst-case completion adapter with margins for memory access time, PCB
propagation, bus load, supply voltage and temperature. Long term, a custom
SRAM macro with replica-bitline completion is the preferred route for an
integrated clockless MatrixFlow tile.
