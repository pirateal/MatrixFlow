# MatrixFlow Resident Thermal Feedback Engine (4x3)

## Purpose

Replace the current host-orchestrated thermal loop with one hardware job. The CPU supplies the initial 4x3 state and a timestep count once; the fabric retains the state, advances it repeatedly, and exposes the final state once.

This is an RTL design target, not a claim that resident feedback is already implemented.

## Baseline

The current demonstrator runs one complete 12-PE batch per timestep. Python packs 12 activation/weight vectors, the SoC loads 96 16-bit RAM words (192 bytes), the CPU launches the NPU, reads 12 accumulators through MMIO, and writes 12 result words (24 bytes). The host repeats that sequence for every timestep.

The current PE array is combinational for the 16-lane dot product and registers its results; the batch controller accepts a full batch and waits for the symbolic completion mesh. It has no local thermal-state bank or autonomous timestep counter.

## Target data path

Use two local banks, each holding 12 signed Q2 bytes (real value = stored integer / 4):

- `state_a[0..11]`: source state for the current timestep.
- `state_b[0..11]`: destination state for the next timestep.

**Why the banks are Q2 rather than packed FP4:** the existing demo initializes one cell to 12.0, while E2M1 FP4 saturates at +/-6. Storing that initial value directly as FP4 would change the first timestep and break equivalence with the existing oracle. Q2 storage preserves the initial 12.0. At each step, the five source terms are quantized to E2M1, multiplied by E2M1 weights, and accumulated by the dot16 PE. The reference state update uses the PE's signed quarter-unit `accum_q2` result (real value = `accum_q2 / 4`), before the separate rounded `fp4_result` output. The resident bank therefore stores the low signed Q2 byte of `accum_q2`; it must not store the rounded FP4 output. This preserves the existing thermal oracle's exact quantization point.
- `active_bank`: selects source/destination roles.
- `steps_remaining`: decremented only after all twelve cells have committed.
- `cell_done[0..11]`: prevents early bank swap.

For each cell, gather centre, left, right, up and down from the source bank. Clamp edge neighbours to the edge cell (zero-flux/Neumann boundary). Form the same five FP4 dot-product terms used by the existing demo. All twelve PEs may calculate in parallel. Write each result into the destination bank. Do not permit any destination value to become a source during the same timestep.

When all twelve result handshakes have completed and the symbolic parent completion event has been accepted:
1. Toggle `active_bank`.
2. Decrement `steps_remaining`.
3. If more steps remain, launch the next cell batch directly from the newly active bank.
4. Otherwise assert `done` and make the final bank available for one result readback.

## Control interface proposal

- `start`: accepted only while idle.
- `initial_state_q2[12*8-1:0]`: 12 signed Q2 values, sampled once on start.
- `step_count`: number of internal timesteps.
- `busy`, `done`, `error`: job status.
- `result_state_q2[12*8-1:0]`: final Q2 state.
- `steps_completed`: completed timestep count.
- `external_state_load_count`, `external_result_read_count`: verification counters in simulation builds.

The first implementation may use a dedicated thermal wrapper around the existing FP4 PE arithmetic rather than altering the generic NPU controller. This isolates the experiment and preserves the baseline.

## Correctness and safety invariants

1. A timestep reads only one source bank and writes only the other.
2. A bank swap occurs exactly once after all 12 PEs and the symbolic completion path finish.
3. No state is read from shared RAM between timestep boundaries.
4. Reset while idle clears status; reset during a job aborts without asserting done.
5. A new start while busy is rejected and cannot corrupt the active job.
6. Step count zero is rejected (or treated as a documented no-op); no implicit infinite loop.
7. The final result is stable until the next accepted start or reset.
8. The FP4 arithmetic, edge convention, and quantization point match the existing host reference exactly.

## Acceptance tests

- Compare every cell and every timestep against the existing Python FP4 oracle.
- Exercise 1, 2, 6 and maximum supported step counts.
- Use non-symmetric initial states so swapped axes and in-place update bugs are visible.
- Check top, bottom, left and right boundary cells.
- Reset/abort at load, compute, completion and final-readback phases.
- Assert exactly one initial-state load and one final-state readback per job, with zero shared-memory state transfers between timesteps.
- Compare cycle count, external RAM words, CPU control cycles and contention against the host-orchestrated baseline.
- Run Icarus simulation and Yosys synthesis on GitHub's CPU runner.

## Staged implementation

- Stage A: executable double-buffer reference model and invariants.
- Stage B: synthesizable resident-state RTL wrapper and self-checking testbench.
- Stage C: SoC/MMIO integration so one CPU start command launches the complete multi-step job.
- Stage D: controlled baseline comparison.

Stage A is complete. Stage B now has a dedicated synthesizable RTL wrapper and self-checking Icarus testbench on the feature branch. The implementation uses two 12-cell Q2 banks, twelve parallel FP4 dot16 PEs, a cell-completion mask, and a parent step-event handshake before every bank swap. The CI simulation and Yosys synthesis must pass before Stage B is considered validated. No hardware performance or SoC data-movement reduction is claimed until Stages B and C pass and the measured counters confirm it.
