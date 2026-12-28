# MatrixFlow event-driven FP4 fabric — first software model

This is the next step beyond the cache-resident bit-sliced kernels: a 32×32
network of FP4 logic tiles connected by local data channels.

## Execution model

Each tile accepts two FP4 inputs (left and top), applies

\`f(a,b,bias) = (a + b + ((a XOR b) >> 1) + bias) mod 16\`

and emits its result to its right and lower neighbours. Boundary inputs arrive
as events. A tile fires exactly once when both inputs have arrived. The
simulator uses an event queue; it has no global logical timestep or clock
scheduler.

The test runs 128 deterministic input trials by default and compares every
tile output against a separate topological reference implementation. It checks
all 1,024 outputs per trial and requires matching checksums.

## What this establishes

- A deterministic 32×32 FP4 dataflow graph can be evaluated by local readiness
  events rather than a global clock-step loop.
- The model exposes event counts, queue high-water mark, and an estimate of
  tile-state storage.
- The tile operation is genuinely nonlinear over FP4 values.

## What it does not establish

This is a CPU-hosted software simulator. The CPU still executes instructions
and uses its own clocked caches. The event queue is not a physical asynchronous
interconnect, and the tile-state estimate is not an SRAM macro area estimate.
No claim of zero clock cycles, autonomous cache execution, silicon timing, or
power reduction is made.

The next hardware-oriented step is to map the same tile interface to:
1. FPGA LUTs and local block RAM, first with a conventional clocked harness.
2. A small asynchronous request/acknowledge channel between tile groups.
3. A custom SRAM/logic macro or ASIC only after the FPGA measurements justify it.

For cache work, keep the event queue and tile state compact, then measure
working-set sensitivity and cache contention separately from correctness.


CI is defined in `.github/workflows/matrixflow-event-fp4-fabric.yml` and pins checkout to the triggering commit SHA.
