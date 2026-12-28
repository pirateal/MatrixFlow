# MatrixFlow four-bank SRAM fabric with local completion guards

This board-oriented wrapper connects the four-tile FP4 network to four
physical-style bidirectional SRAM buses and gives each SRAM its own
local-reference timing guard.

## Completion architecture

The SRAM does not provide a data-valid pin. Each bank's active-low CE signal
creates an asynchronous event. A toggle synchronizer transfers that event to
the local 100 MHz timing-reference domain, where the adapter waits for the
programmed read or write interval plus guard margin. Completion then returns
to the tile's asynchronous request/acknowledge interface.

The timing reference is used only inside the four memory-interface adapters.
The FP4 tile datapath, fork/join network and backpressure propagation have no
global compute clock.

## Timing profile used for the demonstrator

The default parameter profile is the ISSI IS61WV5128BLL-10TLI:
- Read access / cycle limit: 10 ns.
- Write cycle limit: 10 ns.
- Additional design guard: 10 ns.
- 100 MHz reference clock: 10 ns per period.
- Calculated wait: two local reference periods, plus synchronizer and
  timer-start latency.

The datasheet limits and derived values are documented in
`SRAM_COMPLETION_GUARD.md`. The 10 ns guard is an engineering parameter for
the simulation and not a complete board timing budget.

## End-to-end simulation

The testbench:
1. Generates and loads four different FP4 truth tables from the image packer.
2. Programs 128 bytes into each of four separate 512K×8-style SRAM models.
3. Uses the completion guards—not the memory models—to generate cycle_done.
4. Runs all 65,536 external FP4 input combinations.
5. Checks 262,144 memory reads, four bus directions, high impedance, stable
   output, sink backpressure and return-to-zero.

Memory models use different read/write response delays so the local guards
must wait long enough for the slowest configured interface.

## Physical-design limitation

This provides a digitally clocked timing guard at the external SRAM boundary.
It is not fully clockless at the board interface, nor does it measure SRAM
DQ validity directly. The asynchronous FP4 fabric remains clockless, but
there is a local reference clock in each memory timing adapter. Real hardware
must include clock tolerance/jitter, PCB delay, DQ load, voltage/temperature
and SRAM part variation. A custom SRAM macro with replica-bitline or
completion-detection output remains the preferred integrated clockless path.


## Completion event capture correction

The first integrated guard run showed that a plain toggle synchronizer lost
alternate short CE# active events: the request toggled twice before the local
100MHz reference clock could sample the intermediate state. The memory models
therefore observed only seven completed writes before the test detected the
wrong count. The completion guard now uses a sticky asynchronous event catcher
that holds each request until the local timing state machine acknowledges
capture. The separate four-phase transaction handshake prevents a new request
from overlapping the previous memory cycle.

The standalone completion guard test passed before this integration. The
integrated guarded four-bank workflow is being rerun with the sticky catcher;
no integrated guarded-fabric pass is claimed until that rerun succeeds.
