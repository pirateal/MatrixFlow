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


## Completion event capture and cycle spacing — PASS

The first integrated guard run showed that a plain toggle synchronizer lost
alternate short CE# active events. The request could toggle twice before the
local 100MHz reference clock sampled the intermediate state. It was replaced
with a sticky asynchronous event catcher that retains each request until the
local timing state machine acknowledges capture.

The completion output is also asynchronously cleared when CE# returns
inactive. This prevents a stale completion from acknowledging a subsequent
request before its new timing interval has elapsed. The testbench/controller
also enforces a 10ns CE#-inactive recovery interval between SRAM cycles.

- Standalone guard: https://github.com/pirateal/MatrixFlow/actions/runs/52271391682 — **PASS**
- Guarded four-bank fabric: https://github.com/pirateal/MatrixFlow/actions/runs/52271142868 — **PASS**
- Exact bank write totals: 128, 128, 128, 128.
- Exact bank read totals: 65,536 per bank.
- End-to-end input combinations: 65,536 passed.
- Aggregate SRAM reads: 262,144.
- Four DQ buses: write ownership, read ownership and high-Z release all passed.

These are RTL simulation results using behavioural SRAM models, not physical
board measurements or timing closure.


## Synthesis portability refinement

The timing adapter's request capture has been refined to use asynchronous reset
assertion with a two-stage synchronised release, rather than a multi-event
asynchronous set/clear process. This preserves capture of short CE# inactive
gaps while presenting a conventional resettable sequential structure to
generic synthesis tools. The SRAM data path and inter-tile network remain
asynchronous; the local reference remains restricted to the memory timing
adapter.


## Generic synthesis of guarded SRAM bus top — PASS

- Workflow: MatrixFlow Guarded SRAM Fabric Synthesis Inspection
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52272347251
- Yosys structural check: zero problems.
- Generic netlist: 210 cells, including 4 latch elements, 12 `$adff` and
  16 `$adffe` cells.
- Exactly one top-level reference clock input, `ref_clk`, is used by the
  four local SRAM timing guards. The FP4 datapath itself has no global
  compute-clock input.
- Four external bidirectional DQ ports remain visible.
- Yosys reports limited support for tri-state logic, so a vendor-specific
  synthesis and pin-level bus check are still required.


## Short CE# inactive-gap stress — in progress

The next regression tightens the controller/testbench recovery interval from
10ns to 5ns. This is below the 10ns local reference-clock period, so the local
clock need not observe the entire inactive interval. The five-nanosecond
interval is above the candidate SRAM's 4ns CE# output-disable bound. This
stress test is intended to validate asynchronous reset assertion and
synchronised re-arm between back-to-back accesses. The updated run is pending;
no result is claimed until CI passes.
