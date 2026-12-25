# MatrixFlow Von Neumann CPU — roadmap and acceptance criteria

**Status snapshot:** 2026-12-25  
**Development branch:** `mf-von-neumann-architecture`  
**Latest main-branch CPU/RTL workflow:** [run #51750278408](https://github.com/pirateal/MatrixFlow/actions/runs/51750278408), successful on source commit `ff2872d639ea740518f260f2b898d5f5128cb4a5` (54 RTL/synthesis steps and 11 Python reference steps). The selectable external-memory prototype separately passed [run #51750638044](https://github.com/pirateal/MatrixFlow/actions/runs/51750638044), [reset-abort run #51751101372](https://github.com/pirateal/MatrixFlow/actions/runs/51751101372), and [Yosys backend synthesis run #51751389690](https://github.com/pirateal/MatrixFlow/actions/runs/51751389690).  
**Branch tip at this status snapshot:** `b698c4f2d2395833f24b5846f74631c38a84b108`. The commits after run #438 primarily update research/CI orchestration; a fresh full Von Neumann workflow on the current tip is still required for release sign-off.

This roadmap separates verified implementation from work that remains open. A passing simulation or synthesis report is not evidence of FPGA timing closure, physical power, or clockless operation.

## Phase 0 — architectural reference

**Status: partial**

- [x] Maintain a deterministic 8-bit stored-program CPU reference and unit tests for ALU, carry network, program counter, register file and CPU behavior.
- [x] Document the 16-bit CPU machine model, memory map and instruction encoding.
- [x] Add an independent instruction-level 16-bit architectural interpreter with unit tests for PC, registers, flags, memory operations, stack behavior and faults.
- [ ] Differentially compare the independent 16-bit interpreter against the RTL for every implemented opcode and boundary case.

**Exit condition:** the independent 16-bit reference and RTL agree on complete architectural state and memory after each retired instruction, including wait-state and fault cases.

## Phase 1 — MatrixFlow functional blocks

**Status: implemented and tested for the current CPU subset**

- [x] 8-bit program counter and conventional/bit-plane register-file representations.
- [x] Conventional and MatrixFlow-oriented ALU, carry and prefix-adder structures.
- [x] 16-bit CPU register-file layouts 0–3, with an AUTO policy (layout 4) derived from the measured fetch policy.
- [x] Data RAM, four-bank memory and shared 256 × 16-bit memory structures.
- [x] Shared-memory arbiter, bus controller, load/store request/ready handshake and instruction-fetch control.
- [x] Directed, randomized and exhaustive reference comparisons for the finite datapath and control cases covered by the testbenches.
- [ ] A general instruction-decoder truth-table lattice and a documented multidimensional control/dependency fabric are not yet implemented as a unified MatrixFlow execution representation.

**Exit condition:** each finite block has an independent expected result and a regression that catches representative wiring, selection, reset and handshake faults.

## Phase 2 — integrated stored-program CPU

**Status: integrated functional RTL; v1 sign-off remains open**

- [x] Integrated synchronous 16-bit, single-issue CPU with eight 16-bit registers (R0 hardwired to zero), 256 × 16-bit unified memory and an 8-bit word address.
- [x] Implement NOP, LDI, ADD, XOR, AND, OR, direct LOAD/STORE, JMP, JZ, register-indirect LOADR/STORER, CALL/RET, extended SUB/SHL/SHR/CMP and HALT.
- [x] Implement memory-backed descending CALL/RET stack with configurable bounds; empty-stack RET and full-stack CALL trap through `debug_stack_fault`.
- [x] Implement illegal extended-opcode trap through `debug_fault`.
- [x] Verify unified-memory self-modifying code and shared-memory ready/valid waits in the documented RTL configurations.
- [x] Inhibit shared-memory writes on CPU reset and verify reset aborts otherwise-ready STORE/CALL transactions at memory waits 0, 1 and 3.
- [x] Verify reset during stalled FETCH, fused PREFETCH, CALL and RET transactions at wait=3; all four dedicated tests passed in run #51749066293.
- [x] Add optional external ready/valid memory backend with internal RAM default; functional external traffic and request stability passed.
- [x] Verify an unaccepted external STORE is withdrawn on reset and does not commit later; backend reset-abort test passed at RF_LAYOUT=0/2 and CPU wait=0/2.
- [x] Synthesize both internal and external memory modes with Yosys `check -assert`.
- [x] Compare conventional and MatrixFlow register-file layouts and baseline/fused-fetch configurations for the tested programs.
- [ ] Add a separate independent 16-bit architectural software model and use it as a second oracle (not just multiple RTL configurations).
- [x] Complete directed RTL reset/fault/ready-valid coverage: accepted-edge STORE/CALL abort, stalled STORE/FETCH/PREFETCH/CALL/RET reset, sticky-fault recovery, request stability and exactly-once side effects. The separate architecture review still remains open.
- [ ] Freeze and review the full v1 ISA and document all reserved encodings and architectural side effects.
- [ ] Interrupts, privilege modes, memory-mapped I/O, byte enables, caches and a general exception model remain out of current v1 scope.

**Exit condition:** independent reference, RTL regression and architecture review agree on the complete documented v1 behavior. No optional feature is required for v1 unless a correctness review identifies it as necessary.

## Phase 3 — structure and execution experiments

**Status: partial**

- [x] Compare several physical register-file organizations and fetch-fusion policies in a common full-CPU synthesis flow.
- [x] Run bounded instruction-mix cycle-count experiments for fused and non-fused fetch at configured memory waits.
- [x] Keep CPU RTL correctness separate from MatrixFlow NPU weight-storage and projection experiments.
- [ ] Compare synchronous global evaluation with event-driven/local-update structures using a fully specified completion condition.
- [ ] Measure node evaluations, communication/queue activity, convergence and total work for nonlinear feedback structures.
- [ ] Compare CPU cache locality, vectorized/fused kernels and memory traffic against an optimized conventional baseline.
- [ ] Demonstrate a useful MatrixFlow execution path, not only an alternative state layout or a smaller stored representation.

**Exit condition:** identical workloads, equal correctness requirements, full metadata/temporary-buffer accounting, repeated measurements and a conventional baseline on the same runner or device.

## Phase 4 — RTL and FPGA

**Status: RTL implemented; optional memory backend simulated and synthesized; FPGA prototype not yet demonstrated**

- [x] Implement synthesizable SystemVerilog for the ALU, register file, program counter, RAM, arbiter, bus controller and integrated CPU.
- [x] Run Icarus Verilog functional, directed, randomized and exhaustive testbenches for documented sub-blocks and integrated programs.
- [x] Run Yosys generic synthesis and Yosys/ABC technology-mapping comparisons.
- [ ] Add formal property checking for reset, mutual exclusion, ready/valid stability, exactly-once transaction effects and architectural equivalence.
- [ ] Target a named FPGA device, report LUT/FF/BRAM use and constrained timing, then test on physical FPGA hardware.

**Exit condition:** reproducible RTL regression plus target-specific FPGA implementation and measurements. Generic cell counts alone do not satisfy FPGA sign-off.

## Phase 5 — physical implementation research

**Status: preliminary mapping only**

- [x] Map selected standalone and full-CPU configurations against the Nangate45 typical Liberty library using Yosys/ABC.
- [x] Repeat mapping candidates and parse area/delay estimates into reports with Pareto comparisons.
- [ ] Run placement, clock-tree, routing and sign-off timing using a complete, constrained physical-design flow.
- [ ] Evaluate real SRAM/register macros, interconnect, congestion, clock/reset distribution, switching activity and power.
- [ ] Compare energy, area, delay, yield and testability against a controlled conventional implementation.
- [ ] Investigate an asynchronous/event-driven variant only after its completion and hazard semantics are specified and verified.

**Exit condition:** physical-design evidence with complete constraints and a reproducible baseline. The current CPU is synchronous; no clockless or low-power result is claimed.

## Current v1 completion gates

1. Update and freeze the ISA documentation, including RF layouts 0–4 and stack fault semantics.
2. Add the independent 16-bit architectural reference and differential retirement tests.
3. Complete the independent reset/fault/handshake audit and architecture review.
4. Re-run the full Von Neumann CPU workflow on the exact release-candidate commit.
5. Reproduce the full-CPU eight-configuration Nangate45 mapping and retain the reports.
6. Publish a v1 checklist with exact commands, workflow links, known limitations and commit SHA.

## Required benchmark record

Every experiment records commit SHA, machine/software versions, input vectors, exact command, correctness result, warm-up/repetitions, runtime, peak memory, memory traffic and whether data is synthetic or real. Hardware reports additionally record toolchain, device/library, constraints, area, timing and power methodology. Storage reduction, approximation error, execution latency and energy must be reported separately.
