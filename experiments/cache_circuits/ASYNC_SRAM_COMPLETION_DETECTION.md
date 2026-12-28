# MatrixFlow asynchronous SRAM completion detection

**Design status:** architecture decision note. The current RTL exposes
`sram_cycle_done` as an external completion input. This is an interface
contract, not a signal normally provided by a commodity asynchronous SRAM.

## 1. What the memory actually guarantees

A conventional asynchronous SRAM is selected by address, chip enable and
output enable. Its data outputs become valid after the relevant maximum access
time has elapsed. Timing names vary by vendor, but common terms include:

- (t_{AA}): address-to-data access time
- (t_{ACE}) / (t_{ACS}): chip-enable-to-data access time
- (t_{DOE}) / (t_{OE}): output-enable-to-data access time
- (t_{OH}): output data hold time
- (t_{RC}): minimum read cycle time

It does not usually emit a separate `data_valid` or `ready` wire. The TI
asynchronous-SRAM interface note explains that the memory is not synchronized
to a clock and that the controller must allow the specified maximum access
time plus its own setup requirements before sampling data.

References:
- Texas Instruments, *TMS320C6000 EMIF to External Asynchronous SRAM Interface*:
  https://www.ti.com/lit/an/spra542a/spra542a.pdf
- MIT 6.111, *Reading an Asynchronous SRAM*:
  https://classes.csail.mit.edu/6.111/f2008/handouts/L07.pdf

## 2. Timing contract for this tile

Let the address, chip-enable and output-enable arrive at the SRAM pins at
(T_A), (T_{CE}) and (T_{OE}). A conservative controller-side data-valid
bound is:

[
T_{VALID} geq
max(T_A+t_{AA},;T_{CE}+t_{ACE},;T_{OE}+t_{DOE})
+t_{RETURN}+t_{MARGIN}
]

The actual symbols and timing relationships must be taken from the selected
device's datasheet. Add package, PCB, output loading, level-shifter and receiver
setup budgets where applicable. The adapter must not assert `sram_cycle_done`
until the bound is satisfied, and it must keep the data stable through the
consumer's acceptance.

Writes need a separate completion condition. The write-enable pulse width,
address/data setup and hold, and write recovery/cycle timing must all be met
before `config_write_ack` is asserted.

## 3. Three possible completion mechanisms

### A. External asynchronous SRAM plus a matched-delay adapter

The adapter launches a delay when the SRAM read request starts. The delay
must exceed the worst-case data path, including the maximum SRAM access time,
board return path and margin. It then asserts `sram_cycle_done` into the
MatrixFlow C-element/handshake path.

This is the simplest board-level prototype, but a plain inverter chain is
not automatically safe. Delay varies with process, voltage, temperature,
loading and routing; the delay element must be characterized and guarded at
all corners. This option is acceptable for a conservative proof-of-concept,
not a claim of zero-risk completion detection.

### B. Custom SRAM macro with replica-bitline completion

For an integrated MatrixFlow memory tile, this is the preferred research
direction. A replica column/bitline is designed to track the access behaviour
of the real SRAM columns. A detector on the replica path produces a local
sense/complete event when the memory has developed enough signal.

A Berkeley 2023 SRAM-generator report explains that replica bitlines track
true bitline discharge across process, voltage and temperature, and that
ordinary logic inverter chains do not track SRAM-cell/bitline delay well.

Reference:
- UC Berkeley EECS Technical Report 2023-137, *SRAM Generator*, Replica Bitline:
  https://www2.eecs.berkeley.edu/Pubs/TechRpts/2023/Archive/EECS-2023-137.pdf

The completion event can directly drive the tile's local request-valid path.
This avoids inventing a global clock for the memory read, but it requires a
custom SRAM macro and analog/mixed-signal characterization.

### C. Delay-insensitive dual-rail completion detection

A more fully asynchronous memory/logic interface could encode data with
valid/spacer transitions and detect completion from the data rails. This
reduces dependence on a matched delay but increases wiring and logic area.
It is more appropriate for a custom memory macro or asynchronous register
file than for a commodity single-rail SRAM chip.

Reference:
- IACR CHES 2006, asynchronous micropipelines and bundled-data versus
  completion-detection techniques:
  https://iacr.org/archive/ches2006/31/31.pdf

## 4. Consequences for current MatrixFlow RTL

The existing signal remains useful:

```systemverilog
input wire sram_cycle_done;
assign out_req = joined_req & sram_cycle_done;
```

Interpret it as the completion output of a separately designed adapter or
SRAM macro. It is not a pin assumed to exist on a generic SRAM.

The present testbench asserts this signal after a fixed simulation delay. That
only checks the request/acknowledge protocol. It is not a characterized
physical delay and must never be quoted as one.

## 5. Recommended implementation sequence

1. Pick one exact asynchronous SRAM part for a board-level experiment and
   extract all maximum read/write timing values across its specified voltage
   and temperature range.
2. Build a conservative external completion adapter and include PCB/receiver
   timing in its budget. Validate with a logic analyser or oscilloscope.
3. Keep that board adapter distinct from a custom on-die solution.
4. In parallel, sketch a custom 128×8 SRAM macro with a replica-bitline
   completion path and local C-element handshake.
5. Compare area, read latency, energy/read and margin against a synchronous
   SRAM/controller baseline.

**Decision:** retain the current `sram_cycle_done` port as an abstract
completion contract. For a true clockless MatrixFlow memory tile, prioritize
replica-bitline completion inside a custom SRAM macro. Use matched-delay
completion only as a conservative external-memory demonstrator.
