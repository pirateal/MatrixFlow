# MatrixFlow 2×2 asynchronous FP4 array

This stage connects four instances of the single-tile asynchronous FP4 block.

## Topology

- T00 sends its result to T01 and T10.
- T01 sends its result to T11.
- T10 sends its result to T11.
- T11 sends the final result to the sink.

T00 implements a fork/join completion rule: it acknowledges its input sources
only after both T01 and T10 acknowledge acceptance. T11 similarly propagates
sink backpressure through both branches. This is essential; a fan-out must not
tell its producer that data is consumed until every required consumer has
accepted it.

## Exhaustive test

The testbench enumerates all 16^4 = 65,536 combinations of the four boundary
FP4 values. It rotates four input-arrival orders, verifies the final value
against an independent recurrence, stalls the sink for 1–7 simulation time
units, checks that output data remains stable and all four upstream acknowledgements
stay low, then accepts the result and completes the return-to-zero phase.

A watchdog detects deadlock. This tests protocol correctness for this fixed
acyclic 2×2 topology; it is not a proof of arbitrary asynchronous networks.

## Physical-design boundary

The RTL contains no clock port. The testbench uses simulation delays only.
A successful RTL simulation does not guarantee hazard-free physical timing,
metastability immunity, FPGA mapping, or power/area benefit. Synthesis and
device-specific asynchronous timing analysis are still required.
