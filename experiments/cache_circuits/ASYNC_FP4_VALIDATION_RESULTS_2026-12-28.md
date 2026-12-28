# MatrixFlow asynchronous FP4 RTL validation results — 2026-12-28

Branch: `matrixflow-three-architecture-lab`

## Single-tile RTL

- Workflow: MatrixFlow Asynchronous FP4 RTL
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52258876226
- Tested commit: `49179a4e53b82f053051d12e0f87d12fbb326ef3`
- Result: **PASS**
- Simulator: Icarus Verilog 12.0 on Ubuntu 24.04
- Exhaustive input pairs: 256 (all 16 × 16 FP4 combinations)
- Handshake: four-phase request/acknowledge, with alternate input arrival order
- Result line: `PASS: 256 FP4 input pairs; asynchronous four-phase handshake; no clock`

## 2×2 interconnected RTL array

- Workflow: MatrixFlow 2x2 Asynchronous FP4 Array
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52258882892
- Tested commit: `7100d4a4bbbe13c95ddcf043d53ddbbbdfac00a3`
- Result: **PASS**
- Simulator: Icarus Verilog 12.0 on Ubuntu 24.04
- Exhaustive boundary combinations: 65,536 (all 16⁴ input combinations)
- Input arrival: four staggered arrival permutations
- Protocol checks: fork/join acknowledgement, downstream sink backpressure, return-to-zero completion, watchdog
- Result line: `PASS: 65536 boundary combinations; 4-tile asynchronous network; fork/join backpressure; no clock`

## 32×32 software event model

- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52258770014
- Computation and reference validation: **PASS**
- Trials: 128
- Tile firings: 131,072
- Input events: 262,144
- Maximum event-queue occupancy: 64
- Estimated tile-state storage: 6,144 bytes
- Aggregate checksum: `9f6c82cfec581682`
- The workflow's artifact-upload step failed because its artifact name contained a literal backslash. The artifact-name expression was corrected in a subsequent commit; the computation and its correctness assertions had already passed.

## What is demonstrated

1. A single FP4 tile can be described and simulated with a Muller C-element and no global clock input.
2. Four such tiles can form a fixed 2×2 acyclic dataflow network.
3. The fan-out from T00 waits for acknowledgement from both downstream consumers before acknowledging upstream input.
4. Backpressure from the sink propagates through the network, and the four-phase return-to-zero handshake completes for every tested boundary combination.
5. The 32×32 CPU-hosted event model produces the same outputs as its separate topological reference over 128 deterministic trials.

## What is not yet demonstrated

- This is RTL simulation, not a fabricated chip or a measured FPGA implementation.
- No silicon timing, energy, area, metastability immunity, or hazard-free routing result is claimed.
- A successful simulation does not prove that an FPGA synthesis flow preserves the intended asynchronous Muller C-element.
- Ordinary CPU caches remain clocked SRAM and do not autonomously execute these operations.
- The current design uses combinational FP4 arithmetic around an asynchronous handshake; it is not yet a programmable SRAM-resident logic fabric.

## Next engineering gates

1. Run synthesis inspection for the C-element and identify a target FPGA family with supported asynchronous primitives or latch resources.
2. Build a 4×4 array with explicit fork/join handling and bounded buffering.
3. Add a repeated transaction stream to test throughput, bubbles, and backpressure under load.
4. Introduce local SRAM-backed configuration/state only after the asynchronous network protocol is stable.
5. Compare the asynchronous implementation with a clocked baseline for area, maximum throughput, energy, and correctness.


## Event-model workflow rerun

- Corrected workflow run: https://github.com/pirateal/MatrixFlow/actions/runs/52258936312
- Tested commit: `d457a548ae239a520958d301d87ba52d994ebe31`
- Result: **workflow PASS**, including the artifact upload.
- This confirms the earlier failure was limited to the escaped artifact-name expression; the event-model validation itself had already passed.


## Generic synthesis inspection

- Workflow: MatrixFlow Asynchronous FP4 Synthesis Inspection
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52259232870
- Result: **PASS**
- Tool: Yosys 0.33 on Ubuntu 24.04
- Top-level 2×2 generic netlist: 41 cells, 120 wires, 231 wire bits
- Inferred state: exactly 4 `$dlatch` cells, one per tile
- Edge-triggered storage: none
- Clock/clk top-level ports: none
- Yosys structural check: 0 problems
- Artifact: [synthesis log and JSON netlist](https://github.com/pirateal/MatrixFlow/actions/runs/52259232870/artifacts/18033649315)

This verifies that the generic Yosys flow preserves the four C-element state holders
as latches and does not introduce clocked flip-flops at this stage. It is not a
technology-mapped FPGA/ASIC result and does not establish safe physical routing,
metastability margins, power or maximum operating rate.


## Extended backpressure stress rerun

- Workflow: MatrixFlow 2x2 Asynchronous FP4 Array
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52259348459
- Tested commit: `71299321ec15d6fc341376f73ff22f0a9e321180`
- Result: **PASS**
- All 65,536 boundary combinations passed again.
- Sink stall: 1–7 simulation time units varied by transaction.
- During every stall, the final request and output remained stable, and all four upstream boundary acknowledgements remained deasserted until sink acceptance.
- Full four-phase return-to-zero handshake passed after acceptance.


## External asynchronous SRAM read tile

- Workflow: MatrixFlow Asynchronous SRAM FP4 Read Tile
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52260879703
- Result: **PASS**
- All 256 FP4 pairs were read through a 128×8 SRAM model.
- Verified seven-bit byte address, low/high nibble selection, external delayed completion, stable output under variable downstream stall, and asynchronous return-to-zero handshake.
- The four-time-unit simulation access delay is a testbench model, not a measured device specification.

## 32×32 FP4 logic-image packer

- Workflow: MatrixFlow FP4 LUT Image Packer
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52260044198
- Result: **PASS**
- Six FP4 functions passed exact 256-entry pack/unpack tests.
- 1,024 tables generated, 128 bytes per table, 131,072 bytes total (128 KiB).
- Image SHA-256: `9e3330814fac62155ab74845f89a6d960e8799bc1fe642b9d03b0a90052512a2`
- Artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52260044198/artifacts/18036715588

## Integrated SRAM programming and compute — pending

The loader testbench was extended to load a real `$readmemh` byte image generated by
`fp4_lut_image.py`, then program the 128-byte SRAM and read all 256 FP4 entries.
A first run failed because the simulation model had the SRAM write output-enable
polarity wrong; that model condition has been corrected. The test now uses a
SystemVerilog string for its image filename and the latest run is queued:

- Latest workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52261703901
- Status at documentation update: queued; no pass is claimed yet.

## 2×2 SRAM-backed fabric — pending

A four-tile array is now committed. Each tile has an independent 128×8 SRAM
truth table and a different operation (nonlinear, XOR/product mix, addition,
multiplication). The testbench checks the 2×2 fork/join network over all 65,536
boundary combinations, representing 262,144 local SRAM reads, with variable
sink backpressure.

- Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52262160525
- Status at documentation update: queued; no pass is claimed yet.

## Current automation note

The branch had 17 queued GitHub Actions runs and no in-progress runs at the
last check. The cache-circuit pilot's broad directory trigger has been narrowed
to its actual benchmark sources, and checkout is pinned to the triggering
commit to avoid launching the same benchmark for unrelated RTL/documentation
changes.


## SRAM image generation and programming refinements

The packer was extended to emit a one-byte-per-line `$readmemh` file alongside
the binary image. The intended validation checks that decoding the text image
reproduces the exact binary bytes. A workflow shell-continuation typo caused
the first attempt to pass a literal backslash to Python; the continuation was
corrected.

- Corrected packer workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52263032317
- Status at report update: queued.
- The earlier non-`$readmemh` 32×32 packer run passed and produced 1,024
  tables / 131,072 bytes, SHA-256
  `9e3330814fac62155ab74845f89a6d960e8799bc1fe642b9d03b0a90052512a2`.

The SRAM programming testbench now loads the exact generated byte image,
programs all 128 bytes through the asynchronous write handshake and reads
all 256 entries back in compute mode. The first loader attempt timed out due
to incorrect output-enable polarity in the simulation write model. That was
corrected; a later testbench filename declaration was changed to a SystemVerilog
string, and shell continuations were fixed.

- Latest single-tile program/compute workflow:
  https://github.com/pirateal/MatrixFlow/actions/runs/52263038927
- Status at report update: queued.

## Four-bank SRAM-loaded 2×2 fabric

A new top-level integrates four SRAM tiles that can each be configured before
computation begins. Four separate byte-write request/acknowledge channels load
128 bytes per bank (512 writes total). The four functions are nonlinear mix,
XOR/product mix, addition and multiplication. Only after all four banks are
idle does the testbench switch to compute mode.

The exhaustive test covers 65,536 external input combinations and checks
65,536 reads per bank (262,144 reads total), end-to-end results, variable
backpressure, stable output and return-to-zero completion.

- Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52263352329
- Status at report update: queued.
- An initial attempt failed at testbench line 1 because the `timescale
  directive's leading backtick was missing. The directive and counter port
  declarations were corrected; the queued run includes those fixes.

## SRAM completion-detection architecture note

Added `ASYNC_SRAM_COMPLETION_DETECTION.md`. It distinguishes the abstract
`sram_cycle_done` interface from a real SRAM pin, compares conservative
matched-delay completion with custom-SRAM replica-bitline completion and
delay-insensitive signalling, and recommends replica-bitline completion for
a future integrated MatrixFlow memory macro. No physical timing adapter has
yet been built or characterized.


## SRAM-loaded four-tile fabric — **PASS**

- Workflow: MatrixFlow SRAM-Loaded 2x2 FP4 Fabric
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52263778848
- Tested commit: `1b97da64b735ba4c346d20e202324945e4070ff3`
- Result: **workflow PASS**, including artifact upload.
- Configuration source: the four-table binary and `$readmemh` image generated by `fp4_lut_image.py`; the testbench consumes the generated text image rather than reconstructing the tables independently.
- Configuration image: 512 bytes, four 128-byte tables in order nonlinear, XOR/product, addition, multiplication.
- Image SHA-256: `d77429b946dd8b1905bdfaacb398d3fd41297c08d5614ff6e63f2dbea3d321b5`
- Programming: 512 acknowledged SRAM byte writes total (128 per bank).
- Compute: all 65,536 four-input combinations passed.
- Memory operations: exactly 65,536 reads per bank, 262,144 SRAM reads total.
- Protocol checks: four-phase handshakes, fork/join completion, variable sink backpressure, stable output, and no early boundary acknowledgement.
- Result line: `PASS: 512 SRAM writes loaded four different FP4 functions; 65536 end-to-end combinations; 262144 SRAM reads; fork/join; variable backpressure; no clock`
- Artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52263778848/artifacts/18037500763

This is the strongest end-to-end RTL proof so far: the logic image generated by
MatrixFlow is loaded into four independent SRAM models through the programming
interface and then executed by the asynchronous four-tile network. It remains
a behavioural SRAM simulation, not physical SRAM or silicon validation.


## SRAM-loaded four-tile array: generated-image integration and synthesis — **PASS**

- Workflow: MatrixFlow SRAM-Loaded 2x2 FP4 Fabric
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52264016996
- Tested commit: `46259e801c3d17d9708b97ec500379e673badcb1`
- Result: **workflow PASS**, including artifact upload.
- The workflow generated the four-table image via `fp4_lut_image.py`, then passed that exact `$readmemh` file into the testbench.
- Image size: 512 bytes; four independent 128-byte functions.
- Image SHA-256: `d77429b946dd8b1905bdfaacb398d3fd41297c08d5614ff6e63f2dbea3d321b5`.
- Programming: 512 acknowledged byte writes (128 per bank).
- Exhaustive compute: 65,536 end-to-end boundary combinations passed.
- Memory traffic: exactly 65,536 reads per bank; 262,144 reads total.
- Handshake: fork/join, variable sink backpressure, stable sink data, no early source acknowledgement, and return-to-zero all passed.

### Generic synthesis of the integrated top level

- Tool: Yosys 0.33
- Yosys structural check: **0 problems**
- Generic cells: 66
  - `$dlatch`: 4 (the four Muller C-element state holders)
  - `$and`: 25
  - `$eq`: 4
  - `$mux`: 12
  - `$not`: 17
  - `$or`: 4
- Edge-triggered storage: none
- Clock ports: none
- Generic memories inferred: 0

The zero-memory count is important: the RTL presents four external SRAM interfaces,
and the testbench models those banks behaviorally. Yosys has not inferred or
implemented on-chip SRAM. The synthesis result verifies the asynchronous
handshake/control structure only, not physical memory integration or cell area.

- Artifact (simulation result, synthesis log, JSON netlist, binary image,
  `$readmemh` image and manifest):
  https://github.com/pirateal/MatrixFlow/actions/runs/52264016996/artifacts/18036537901


## Independent SRAM access-time stress — **PASS**

- Workflow: MatrixFlow SRAM-Loaded 2x2 FP4 Fabric
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52264295979
- Tested commit: `10ece187ad3f67d4e1706b8f0368ca8ce3a15588`
- Result: **workflow PASS**, including artifact upload.
- The same generated 512-byte/four-function image was used.
- Each SRAM model used a different simulation-only completion delay:

| Tile | Read delay | Write delay |
|---|---:|---:|
| T00 | 4 | 5 |
| T01 | 6 | 7 |
| T10 | 8 | 9 |
| T11 | 10 | 11 |

- Programming: 512 acknowledged SRAM writes passed.
- Computation: all 65,536 end-to-end input combinations passed.
- Memory traffic: 262,144 reads; exactly 65,536 per bank.
- Fork/join, variable backpressure, stable output and no early acknowledgements passed.
- Synthesis: 66 generic cells, including four `$dlatch` C-elements; no DFFs,
  no clock port, zero Yosys structural problems.
- Artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52264295979/artifacts/18037452191

The unequal response delays are deliberately not physical SRAM speed
measurements. They verify that the four-tile network follows each bank's
local completion event rather than relying on lockstep memory timing.


## Bidirectional physical-style SRAM bus wrapper — **PASS**

- Workflow: MatrixFlow Asynchronous SRAM Bidirectional Bus
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52266769968
- Tested commit: `8f373732ca0a38f7344271fbd8a321da93a259bb`
- Result: **workflow PASS**, including artifact upload.
- Wrapper: `fp4_async_sram_bus_wrapper.sv`
- SRAM contract: 19-bit address, 8-bit bidirectional DQ, active-low CE/OE/WE.
- Address mapping: tile A[6:0] mapped to SRAM A[6:0], A[18:7] tied low.
- Configuration: 128-byte logic image loaded with 128 acknowledged writes.
- Compute: all 256 FP4 input pairs read and checked.
- Bus direction: host drives DQ only during writes; SRAM model drives DQ only during reads; both release DQ during idle.
- High-impedance checks passed after every write and read transaction.
- Four-phase request/acknowledge and variable downstream stalls passed.
- Result line: `PASS: physical-style 19-bit SRAM address mapping; bidirectional DQ writes/reads; 128-byte configuration; 256 FP4 lookups; bus high-Z checks; asynchronous handshakes; no clock`
- Artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52266769968/artifacts/18036629648

The SRAM timing model used 10ns read and 12ns write delays only to exercise
the protocol. Those are simulation parameters, not characterized device
access times. The one-picosecond testbench settle points allow Verilog
continuous assignments and tri-state resolution to propagate before checks;
they are not hardware delay elements.

The candidate-device section in
`FP4_ASYNC_SRAM_BUS_WRAPPER.md` documents ISSI IS61WV5128BLL-10TLI as a
possible 512K×8 board demonstrator, while noting supplier lifecycle
disagreement and the 44-pin TSOP-II PCB requirement. No physical part or
board has yet been tested.


## Guarded four-bank SRAM fabric with local completion adapters — **PASS**

- Workflow: MatrixFlow Guarded Four-Bank SRAM Fabric
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52271142868
- Tested commit: `bb9222739ae88eeff033cc1fb58506bf7e5ae73a`
- Result: **workflow PASS**, including artifact upload.
- Four independent SRAM timing guards used the candidate 100MHz local
  reference profile (10ns device bound + 10ns additional guard).
- Configuration: exactly 128 writes to each SRAM bank; 512 writes total.
- Compute: all 65,536 end-to-end input combinations passed.
- SRAM traffic: exactly 65,536 reads per bank; 262,144 reads total.
- Physical-style interface: four bidirectional DQ buses, direction checks and
  high-impedance release passed.
- Asynchronous fabric: fork/join, backpressure, stable output and no early
  source acknowledgement passed.
- The local 100MHz reference is confined to memory-completion adapters; the
  FP4 arithmetic and inter-tile dataflow remain asynchronous.
- The testbench holds CE# inactive for a further 10ns between memory
  transactions to satisfy the minimum SRAM cycle spacing.

The first versions revealed two real integration hazards: a toggle
synchronizer can lose closely spaced events, and a previous cycle's done flag
can momentarily acknowledge a new request. The final guard uses a sticky
asynchronous event catcher, suppresses completion while a new event is
pending, and clears the done latch asynchronously when CE# is released.

## Standalone SRAM completion guard — **PASS**

- Workflow: MatrixFlow SRAM Completion Guard
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52271391682
- Result: **PASS** for nine repeated read/write requests with varied request
  phases relative to the 100MHz reference.
- No completion during the first three local reference edges.
- Completion asserted after the programmed memory wait, remained high while
  CE# was active, and cleared immediately when CE# was released.
- Timing budget: 10ns limiting read/write parameter + 10ns guard =
  20ns minimum timer interval (two 100MHz periods), plus synchronizer and
  timer-start latency.

These tests validate the digital interface protocol under the stated
simulation conditions only. They do not establish a physical board's
worst-case timing, metastability margin or SRAM data-valid behaviour.


## Guarded SRAM fabric — generic synthesis inspection — **PASS**

- Workflow: MatrixFlow Guarded SRAM Fabric Synthesis Inspection
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52272347251
- Result: **PASS**, Yosys structural check reported zero problems.
- Generic flattened netlist: 210 cells.
- Sequential elements: 12 `$adff`, 16 `$adffe`, four `$dlatch`.
- External timing reference: one top-level `ref_clk` input.
- Four bidirectional DQ ports are retained at top level.
- No internal SRAM macro is inferred.

Yosys warns that generic tri-state support is limited. This is a frontend
structural check, not proof that a particular FPGA/ASIC implements the
bidirectional memory bus or the asynchronous cells correctly.


## Split-bus FPGA I/O boundary — **PASS**

The SRAM bus has been refactored into a vendor-neutral core with separate
`sram_dq_in`, `sram_dq_out`, and `sram_dq_oe` signals. Tri-state behaviour
is isolated in the board-facing adapter. The split core's Yosys netlist has
three generic cells and zero tri-state cells.

- Standalone split core simulation and synthesis: PASS
  https://github.com/pirateal/MatrixFlow/actions/runs/52273495753
- Single-bank bus integration: PASS
  https://github.com/pirateal/MatrixFlow/actions/runs/52273611461
- Four-bank bus integration: PASS
  https://github.com/pirateal/MatrixFlow/actions/runs/52273611394
- Guarded four-bank integration: PASS
  https://github.com/pirateal/MatrixFlow/actions/runs/52273611363

The full four-bank tests continue to pass 65,536 end-to-end combinations and
262,144 SRAM reads. This validates RTL behaviour only. A vendor-specific
IOBUF/ALTIOBUF mapping and electrical board validation remain outstanding.
