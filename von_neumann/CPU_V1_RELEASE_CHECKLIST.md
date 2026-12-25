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
- [x] Optional external valid/ready backend interface (`USE_EXTERNAL_MEMORY=1`) with internal inferred memory retained as default.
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
- [ ] Complete independent architecture and hazard review; resolve or document every blocker. Review report documents remaining target-specific memory macro/latency adaptation and full physical validation.
- [ ] Complete the full-CPU synthesis/timing audit with exact repeated measurements and documented constraints.
- [ ] Re-run the complete Von Neumann workflow on the exact release-candidate branch head.
- [ ] Freeze the ISA and this checklist to the same commit; require reviewer approval before merging to `main`.

## Reproduction and evidence

The authoritative CI entry point is [`.github/workflows/matrixflow-von-neumann.yml`](../.github/workflows/matrixflow-von-neumann.yml). The latest main-branch validation is [run #51750278408](https://github.com/pirateal/MatrixFlow/actions/runs/51750278408), successful on source commit `ff2872d639ea740518f260f2b898d5f5128cb4a5`: 11/11 Python reference steps and 54/54 RTL/synthesis steps passed. The external-backend prototype separately passed [55/55 RTL steps and 11/11 Python steps in run #51750638044](https://github.com/pirateal/MatrixFlow/actions/runs/51750638044), [four reset-abort combinations in run #51751101372](https://github.com/pirateal/MatrixFlow/actions/runs/51751101372), and [internal/external synthesis in run #51751389690](https://github.com/pirateal/MatrixFlow/actions/runs/51751389690). The merged candidate must rerun all workflows.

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
