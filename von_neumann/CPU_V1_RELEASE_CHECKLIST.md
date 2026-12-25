# MatrixFlow 16-bit CPU v1 release checklist

**Target branch:** `mf-von-neumann-architecture`  
**Status:** engineering release candidate; not yet signed off  
**Machine model:** synchronous, single-issue, 16-bit stored-program CPU

## Architectural contract

- [x] 16-bit instructions and 16-bit data words.
- [x] 8-bit word addresses and 256 × 16-bit unified memory.
- [x] Eight 16-bit architectural registers; R0 reads as zero and ignores writes.
- [x] Two asynchronous register-file read ports and one synchronous write port.
- [x] Register-file layouts 0–3, plus AUTO layout 4 selected by the fetch policy.
- [x] Direct and register-indirect LOAD/STORE operations.
- [x] NOP, LDI, ADD, XOR, AND, OR, JMP, JZ, CALL, RET and HALT.
- [x] Extended SUB, logical SHL/SHR and equality CMP operations; illegal extended sub-opcodes trap.
- [x] Shared-memory request/ready handshake; instruction fetch and data transactions share one physical channel.
- [x] Optional fetch fusion for completed non-memory instructions.
- [x] Descending memory-backed stack with configurable `STACK_TOP` and `STACK_BOTTOM`.
- [x] Empty-stack RET and full-stack CALL set `debug_stack_fault` without issuing an invalid memory transaction.
- [x] Illegal instruction trap uses `debug_fault`.

## Existing verification evidence

- [x] 8-bit ALU and adder topology simulation, including exhaustive 8-bit operand comparisons.
- [x] 16-bit ALU layout comparisons and deterministic randomized vectors.
- [x] Register-file layout equivalence.
- [x] Integrated CPU program tests for implemented base instructions.
- [x] Direct and register-indirect memory tests.
- [x] CALL/RET nested stack tests at configured memory waits 0, 1 and 3.
- [x] Stack-bound tests for empty RET and stack overflow at configured memory waits 0, 1 and 3.
- [x] Reset-abort test proves an otherwise-ready STORE and CALL stack push do not commit on the reset edge, at waits 0, 1 and 3.
- [x] Reset during stalled FETCH, fused PREFETCH, CALL and RET at wait=3; all four dedicated tests passed in run #51749066293.
- [x] Self-modifying-code test against the unified memory model.
- [x] Fetch-fusion workload sweep and architectural comparison.
- [x] Yosys generic synthesis and Nangate45 Yosys/ABC mapping reports for selected layouts.
- [x] Controller layout report parser checks repeated measurements and Pareto ranking.
- [x] Latest eight-configuration full-CPU Nangate45 mapping repeated each area/timing result twice and generated a Pareto artifact in run #51745788449.

## Required before v1 sign-off

- [x] Add an independent instruction-level 16-bit architectural interpreter and focused unit tests. The model captures architectural effects, not clock cycles or bus latency.
- [x] Differentially compare a representative 16-bit instruction/stack/fault program against the independent interpreter after each retirement, including all registers, PC, Z, stack state, faults and full memory, across 21 configurations.
- [ ] Expand the differential suite to cover every remaining opcode encoding and boundary operand combination; reset-recovery scenarios are covered by separate directed RTL benches.
- [x] Directed RTL reset/fault/ready-valid tests: accepted-edge and stalled reset phases, sticky-fault recovery, held request payloads and exactly-once side effects.
- [x] Complete independent architecture and hazard review; findings and remaining physical-integration limits are documented in draft PR #22. Reviewer acceptance is still required.
- [x] Complete the independent pre-layout full-CPU Nangate45/Yosys-ABC audit: eight RF/fetch configurations repeated twice with exact matching results in run #51748053904. This is not physical STA or FPGA timing.
- [ ] Re-run the complete Von Neumann workflow on the exact release-candidate branch head.
- [ ] Freeze the ISA and this checklist to the same commit; require reviewer approval before merging to `main`.

## Reproduction and evidence

The authoritative CI entry point is [`.github/workflows/matrixflow-von-neumann.yml`](../.github/workflows/matrixflow-von-neumann.yml). Exact current PR-head validation: [run #51750278408](https://github.com/pirateal/MatrixFlow/actions/runs/51750278408), source commit `ff2872d639ea740518f260f2b898d5f5128cb4a5`; Python reference 11/11 and RTL/synthesis 54/54 passed. Artifacts: [full CPU mapping report](https://github.com/pirateal/MatrixFlow/actions/runs/51750278408) and controller mapping report. Independent PPA audit: [run #51748053904](https://github.com/pirateal/MatrixFlow/actions/runs/51748053904).

Relevant recorded runs:

- [Full Von Neumann CPU/RTL run #438](https://github.com/pirateal/MatrixFlow/actions/runs/51714348864) — passed both the CPU-reference and RTL-simulation jobs at commit `08155ffead8f6f5d791598ef374bf515f82a8238`.
- [Full CPU mapping run #422](https://github.com/pirateal/MatrixFlow/actions/runs/51708903022) — repeated eight-configuration Nangate45 mapping and fused-fetch architectural comparison passed.
- [CPU research-factory run #31](https://github.com/pirateal/MatrixFlow/actions/runs/51721861567) — research factory passed on branch tip `b698c4f2d2395833f24b5846f74631c38a84b108`; this is not a replacement for the full Von Neumann workflow.

## Explicit limitations

- The implementation is synchronous. Clockless/asynchronous operation is not demonstrated.
- The shared 256 × 16-bit memory is a functional inferred-array model, not a characterized SRAM macro or complete physical memory subsystem.
- Nangate45 results are synthesis/technology-mapping estimates, not placed-and-routed STA, FPGA fit or measured silicon.
- No power, energy, yield or physical silicon measurements are available.
- Interrupts, privilege modes, general exceptions, multiply/divide, full NZCV flags, byte enables, cache hierarchy and memory-mapped I/O are outside current scope.
- Fetch-fusion cycle savings are workload-specific RTL cycle counts, not proof of higher physical clock frequency or wall-clock speedup.


## Current handoff — 2026-12-26

- **Implementation status:** functional synchronous 16-bit single-issue CPU v1 RTL candidate; exact PR-head CPU reference and RTL/synthesis CI is green (run #51750278408, 11/11 + 54/54). The latest branch workflow inspected also passed both `cpu-reference` and `rtl-simulation` jobs (run #51750278408).
- **Independent evidence:** PPA repeatability audit passed (PR #23 / run #51748053904); independent architecture/hazard review is recorded in PR #22. Keep the implementation and review PRs in draft until reviewers accept scope and limitations.
- **Memory integration:** optional external single-outstanding ready/valid backend is in separate draft PR #24. Its exact candidate reports 55/55 RTL/synthesis + 11/11 Python, reset-abort matrix and internal/external Yosys synthesis passing (runs #51752430962, #51752430825, #51752430728). Do not assume this is part of PR #17 until the branch ancestry and PR review confirm it.
- **Remaining acceptance:** (1) broaden retirement-state differential coverage across remaining opcode encodings and boundary operands; (2) reconcile/review PR #24 and the external-memory reset contract; (3) obtain independent reviewer sign-off on arbiter mutual-exclusion and target-memory assumptions; (4) rerun all required workflows on the final chosen merge candidate; (5) freeze ISA/checklist to that candidate and secure approval before merge.
- **Physical limitations:** synchronous only; no clockless/asynchronous proof; no characterized SRAM/BRAM macro or FPGA fit; Nangate45 is pre-layout mapping, not placed-and-routed STA, power, energy or silicon evidence. The behavioral 256 × 16 memory is not a physical memory subsystem.
- **Next owner action:** review draft PRs [#17](https://github.com/pirateal/MatrixFlow/pull/17), [#22](https://github.com/pirateal/MatrixFlow/pull/22), [#23](https://github.com/pirateal/MatrixFlow/pull/23), and [#24](https://github.com/pirateal/MatrixFlow/pull/24); approve only after the above acceptance points are resolved.
