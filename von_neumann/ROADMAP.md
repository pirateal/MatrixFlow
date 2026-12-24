# Roadmap and acceptance criteria

## Phase 0 — Golden reference
- [x] Create isolated project branch.
- [ ] Define a tiny stored-program ISA and memory map.
- [ ] Implement deterministic CPU interpreter.
- [ ] Unit-test every instruction and edge case.
- [ ] Add trace output for PC, IR, registers, flags and memory writes.

**Pass condition:** programs produce deterministic, documented architectural state and memory traces.

## Phase 1 — MatrixFlow functional blocks
- [ ] Register file as a multidimensional state tensor.
- [ ] Memory/address decoder and read/write control planes.
- [ ] Boolean ALU and carry logic.
- [ ] Instruction decoder as a truth-table lattice.
- [ ] Control/dependency graph and state transition model.

**Pass condition:** each block matches the golden model exhaustively where the input space is finite.

## Phase 2 — Whole computer
- [ ] Execute the same programs on the classical and MatrixFlow models.
- [ ] Compare complete state after every retired instruction.
- [ ] Add stack, branches, call/return, interrupts and memory-mapped I/O.
- [ ] Add configurable 2D/3D/4D/6D layouts and measure layout overhead.

**Pass condition:** cycle/instruction traces and externally observable behaviour match exactly.

## Phase 3 — Architecture experiments
- [ ] Compare synchronous sweeps with event-driven local updates.
- [ ] Measure total node evaluations, queue activity and convergence.
- [ ] Test nonlinear feedback only where its semantics are well-defined.
- [ ] Evaluate cache locality, vectorization and fused CPU kernels.
- [ ] Separate storage compression from execution acceleration.

**Pass condition:** reproducible benchmark on identical workloads, with correctness and full overhead accounting.

## Phase 4 — RTL and FPGA
- [ ] Specify a MatrixFlow 4-bit ALU and register file.
- [ ] Implement synthesizable SystemVerilog.
- [ ] Run formal or exhaustive equivalence checks.
- [ ] Synthesize and report LUTs, registers, timing and power estimates.
- [ ] Prototype on FPGA and compare with conventional RTL.

**Pass condition:** hardware equivalence plus measured implementation results.

## Phase 5 — Integrated-circuit research
- [ ] Map state, couplers, local interconnect and completion detection.
- [ ] Evaluate SRAM/register structures and wiring cost.
- [ ] Build standard-cell implementation and physical-design estimates.
- [ ] Compare area, timing, power, yield and testability with baseline.

**Pass condition:** physical-design evidence. Do not infer silicon feasibility from a software tensor model.

## Required benchmark record

Every experiment records commit SHA, machine/software versions, input vectors, exact command, correctness result, warmup/repetitions, runtime, peak memory, memory traffic, and whether data is synthetic or from a real workload. Hardware reports additionally record toolchain, constraints, cell library/device, area, timing and power methodology.
