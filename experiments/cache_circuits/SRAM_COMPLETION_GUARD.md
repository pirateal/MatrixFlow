# MatrixFlow asynchronous SRAM completion guard

## Why this block exists

A commodity asynchronous SRAM provides address, CE#, OE#, WE# and DQ pins.
It does not normally provide a `data_valid` output. The MatrixFlow tile uses
`sram_cycle_done` as an abstract completion event, so a physical design must
generate that signal conservatively.

This prototype adds a local-reference-clock timing guard. It is not a clock
for the FP4 fabric: the tile datapath and inter-tile request/acknowledge
handshakes remain asynchronous. The reference clock is used only to impose a
safe minimum wait at the external SRAM boundary.

## Candidate timing profile

The initial profile is the ISSI IS61WV5128BLL-10TLI 512K×8 asynchronous SRAM.
The manufacturer's datasheet gives the -10 speed-grade timing limits:

| Parameter | Symbol | Maximum/minimum bound |
|---|---|---:|
| Read cycle time | tRC | 10 ns minimum cycle |
| Address access | tAA | 10 ns maximum |
| CE access | tACE | 10 ns maximum |
| OE access | tDOE | 4.5 ns maximum |
| Write cycle | tWC | 10 ns minimum cycle |
| CE to write end | tSCE | 8 ns minimum |
| Address setup to write end | tAW | 8 ns minimum |
| WE pulse, OE high | tPWE1 | 8 ns minimum |
| Data setup to write end | tSD | 6 ns minimum |

The current bus wrapper keeps OE# HIGH during writes, so the applicable
minimum WE pulse is tPWE1. If a future wrapper permits OE# LOW during writes,
the more conservative tPWE2 requirement (10 ns minimum) must be used.

For this profile, the limiting read parameter is 10 ns and the limiting write
parameter is 10 ns. With an additional 10 ns design guard, the minimum
programmed waits are 20 ns for reads and 20 ns for writes.

At a 100 MHz local reference frequency, that is two reference periods. The
implemented RTL adds request-event synchronisation and a timer-start state
before counting those periods, so the actual request-to-completion interval
is longer. The simulation test checks that the guard never completes early.

Official manufacturer datasheet:
https://www.issi.com/WW/pdf/61-64WV5128Axx-Bxx.pdf

Relevant datasheet read/write tables are pages 9 and 12 in the PDF pagination
(the document pages may differ from the viewer's zero-based page numbering).

## Circuit operation

1. A rising edge of the SRAM active request (CE# low) sets a sticky local
   request-pending flag.
2. The flag remains asserted until the local reference-clock domain
   acknowledges that it has captured the request. Closely spaced events
   therefore cannot cancel one another as they can with an unacknowledged
   toggle synchronizer.
3. WE# passes through a two-stage synchronizer to select the read or write
   timing budget.
4. A counter waits the configured number of reference-clock periods.
5. The guard asserts `cycle_done` while the request remains active.
6. When CE# rises, `cycle_done` is gated low immediately.

The timing controller uses asynchronous assertion and synchronised
release. CE# inactive immediately clears the local timer/controller state.
When CE# becomes active, a two-stage release synchronizer delays controller
operation until the request has been present across reference-clock edges.
This also re-arms the controller if the CE# inactive gap is shorter than one
reference period: the asynchronous assertion is not dependent on the local
clock sampling the gap. The controller uses an `armed` state so it starts
exactly once per CE# assertion and cannot re-run while CE# remains active.


## Verification

The Icarus Verilog test runs repeated read and write cycles with different
request phases relative to the 100 MHz local reference. It checks:
- no completion during the first three reference-clock edges after request;
- completion occurs for both read and write modes;
- completion remains asserted while CE# remains active;
- completion clears immediately when CE# is released;
- repeated cycles do not reuse stale completion.

The Python calculator emits a machine-readable budget and independently
checks the 10 ns + 10 ns = 20 ns, two-cycle values.

## Critical physical-design limitations

This is a conservative digital timing prototype, not a characterized board
implementation. The reference clock source must meet frequency and jitter
limits. A real design must budget PCB propagation, output loading, input
thresholds, level translators (if any), SRAM timing across voltage and
temperature, local oscillator tolerance, and receiver setup/hold.

The guard does not measure when DQ actually becomes valid. It assumes the
datasheet's worst-case access interval has elapsed. Its asynchronous reset
assertion and synchronous release structure is intended to use standard
resettable sequential cells, but recovery/removal and metastability analysis
must still be performed for the actual selected library and board. It is therefore a
bundled-data completion adapter, not delay-insensitive completion detection.

For a custom on-die MatrixFlow SRAM macro, replica-bitline completion or
completion detection from the memory array is the preferred long-term
clockless solution. The local-reference-clock guard is intended as a practical
board demonstrator and may be replaced by a characterized asynchronous
one-shot/delay macro when its PVT behaviour is proven.


## Validation results

### Standalone timing guard — PASS

- Workflow: MatrixFlow SRAM Completion Guard
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52271391682
- Result: **PASS**
- Nine repeated asynchronous read/write requests with varied phase relative
  to the local 100MHz reference clock.
- Datasheet timing calculator: 10ns read/write limit + 10ns guard =
  20ns / two reference periods.
- No completion during the first three reference-clock edges; completion
  subsequently asserted and cleared immediately when CE# returned inactive.

### Four-bank guarded physical-style SRAM fabric — PASS

- Workflow: MatrixFlow Guarded Four-Bank SRAM Fabric
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52271142868
- Result: **PASS**, including artifact upload.
- Each of four SRAM interfaces used its own local completion guard.
- 512 configuration writes completed (128 per bank).
- 65,536 end-to-end FP4 input combinations passed.
- 262,144 SRAM reads completed (65,536 per bank).
- Four bidirectional DQ buses passed direction and high-impedance checks.
- The core FP4 datapath remained asynchronous; the 100MHz clock was local
  to the four external-memory timing guards.

The integrated test also preserves a 10ns CE#-inactive recovery interval
between memory operations, in addition to the active read/write wait. This
reflects the SRAM minimum cycle timing requirement in the controller/test
sequence. All timing in this result remains a behavioural simulation;
no physical SRAM board or completion circuit has been measured.
