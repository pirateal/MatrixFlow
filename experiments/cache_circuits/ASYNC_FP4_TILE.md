# MatrixFlow asynchronous FP4 tile — RTL proof of concept

This is the first hardware-description-language step after the 32×32 software
event simulator. It implements one FP4 tile with a clockless four-phase
request/acknowledge interface.

## Interface and operation

- Two 4-bit inputs: left and top.
- Each input has an independent request signal.
- A Muller C-element joins the requests: its output rises only after both
  requests rise, and falls only after both requests fall.
- The downstream output request remains asserted until the senders and receiver
  complete the four-phase return-to-zero handshake.
- The tile computes
  \`(left + top + ((left XOR top) >> 1) + 1) mod 16\`.

There is deliberately no clock input or clocked always block in the tile RTL.
The testbench uses simulation delays to model signal propagation and verify
protocol sequencing; those delays are not hardware clock cycles.

## Verification

The testbench exhaustively tests all 256 pairs of FP4 input values, alternates
which input request arrives first, checks the output, and completes the
four-phase handshake for every pair. A watchdog detects deadlock.

## Important hardware caveats

This is an RTL proof of concept, not a fabricated or timing-closed circuit.
The Muller C-element is represented using a level-sensitive latch construct.
Synthesis support and mapping are FPGA-vendor/tool dependent; a generic FPGA
may not preserve the intended asynchronous behaviour or guarantee hazard-free
routing. The first target is simulation and synthesis inspection. Physical
implementation requires a device-specific flow, timing constraints, metastability
analysis at asynchronous boundaries, and likely a small custom test chip or
supported asynchronous FPGA resources.

The tile is not yet SRAM compute-in-memory. The next integration step is to
place tile state and configuration in a local memory bank, then measure whether
the memory access and interconnect costs justify the design.
