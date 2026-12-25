# Integrated 16-bit von Neumann CPU

## Scope and machine model

The integrated CPU is a synchronous, single-issue, 16-bit stored-program machine. It contains an execution unit, selectable register file and ALU, a fetch/execute controller, a shared-memory arbiter, and one unified 256 × 16-bit memory. Instruction fetches and data transactions use the same physical request channel.

| Property | Current v1 implementation |
|---|---|
| Instruction width | 16 bits |
| Data width | 16 bits |
| Address width | 8-bit word address |
| Unified memory | 256 words × 16 bits |
| Registers | Eight 16-bit registers; R0 hardwired to zero |
| Register-file ports | Two asynchronous read ports, one synchronous write port |
| Condition state | One zero flag (Z) |
| Execution | Synchronous, single issue |

The machine's canonical instruction encodings and exact field semantics are specified in [CPU16_ISA.md](CPU16_ISA.md). Non-canonical values in fields that an opcode does not consume are ignored by the current RTL; software should use the canonical zero-filled encodings. The defined illegal-instruction trap is opcode E with sub-opcode 4–7.

## Instruction set

| Opcode | Mnemonic | Architectural operation |
|---:|---|---|
| 0 | NOP | No architectural state change; advance PC. |
| 1 | LDI | Zero-extend the 8-bit immediate into R[rd]. |
| 2 | ADD | R[rd] ← R[ra] + R[rb] (16-bit modular result). |
| 3 | XOR | R[rd] ← R[ra] XOR R[rb]. |
| 4 | AND | R[rd] ← R[ra] AND R[rb]. |
| 5 | OR | R[rd] ← R[ra] OR R[rb]. |
| 6 | LOAD | R[rd] ← MEM[address8]. |
| 7 | STORE | MEM[address8] ← R[rd]. |
| 8 | JMP | PC ← target8. |
| 9 | JZ | Branch to target8 when Z=1; otherwise advance. |
| A | LOADR | R[rd] ← MEM[R[ra][7:0]]. |
| B | STORER | MEM[R[ra][7:0]] ← R[rd]. |
| C | CALL | Push zero-extended PC+1 to the bounded memory stack and branch. |
| D | RET | Pop the saved return PC from the bounded memory stack. |
| E | Extended | Sub-opcodes 0–3: SUB, SHL, SHR, CMP; 4–7 fault. |
| F | HALT | Enter the halted state. |

LDI, arithmetic/logic operations, extended arithmetic/compare and LOAD/LOADR update Z. Stores, branches, CALL and RET do not update Z. CMP sets Z when its two source registers are equal and does not write a destination register. There are no carry, negative or signed-overflow architectural flags in v1.

## Register-file and ALU layouts

The register file has four physical implementations plus an AUTO policy:

- RF_LAYOUT=0: conventional word-major storage with variable-index reads.
- RF_LAYOUT=1: MatrixFlow bit-plane storage with variable-index reads.
- RF_LAYOUT=2: MatrixFlow bit-plane storage with shared one-hot decode and masked-OR reads.
- RF_LAYOUT=3: word-major storage with shared one-hot decode and masked-OR reads.
- RF_LAYOUT=4: compile-time AUTO choice; layout 2 without fetch fusion, layout 3 with fetch fusion.

All physical layouts preserve the same 112 writable state bits (R1–R7); R0 always reads as zero and ignores writes. See [CPU16_REGISTER_FILE.md](CPU16_REGISTER_FILE.md).

The five production ALU choices are:

- ALU_LAYOUT=0: native arithmetic reference.
- ALU_LAYOUT=1: 4×4 grouped-carry lattice.
- ALU_LAYOUT=2: Kogge–Stone-style prefix.
- ALU_LAYOUT=3: Brent–Kung group-prefix.
- ALU_LAYOUT=4: direct local 4-bit equations with parallel group prefix.

These are combinational logic structures between synchronous state elements. ALU correctness and topology results are in [CPU16_MATRIXFLOW_ALU.md](CPU16_MATRIXFLOW_ALU.md).

## Unified memory and request protocol

The functional memory model is an inferred 256 × 16-bit array with asynchronous reads and synchronous writes. Instruction fetches are read-only; data accesses may read or write. The CPU controller guarantees mutually exclusive fetch and data requests and instantiates the arbiter in exclusive-request mode. The general arbiter remains parameterized for independent two-client round-robin use.

LOAD, STORE, LOADR, STORER, CALL and RET hold the data request and its address/payload stable until the shared-memory ready handshake is accepted. The CPU exposes a deterministic MEMORY_WAIT_CYCLES model for simulation; it defaults to zero and does not represent a characterized SRAM, DRAM or cache.

### Reset and transaction abort semantics

Reset is synchronous. On a reset edge, the controller returns to FETCH at PC=0; the execution unit clears registers, Z/fault state, stack pointer and stack depth; and the wait-state counter is cleared. Unified memory contents are preserved.

A request that is in flight when reset is asserted is aborted. In particular, the shared-memory write commit is inhibited on any edge where reset is high, so a STORE or CALL stack push cannot modify memory while the CPU architectural state is being reset. Regression coverage also asserts reset during stalled FETCH, fused PREFETCH, CALL and RET traffic, while checking memory preservation, request withdrawal, stack reset and successful restart.

## Internal and external memory backend

The CPU defaults to `USE_EXTERNAL_MEMORY=0`, which selects the inferred 256 × 16-bit internal memory and preserves existing simulation/program-image loading. Set `USE_EXTERNAL_MEMORY=1` to connect an external SRAM wrapper, FPGA BRAM controller or memory controller through `mem_req_valid`, `mem_req_access_kind`, `mem_req_write_enable`, `mem_req_address`, `mem_req_write_data`, `mem_req_ready` and `mem_rsp_read_data`.

The interface is single-outstanding and ready/valid. The CPU holds request metadata stable until `mem_req_ready` accepts the transfer. Read data must be valid on the acceptance edge; writes commit only on `valid && ready && access_kind && write_enable`. `MEMORY_WAIT_CYCLES` remains an optional deterministic pre-issue delay and combines with actual backend readiness; it no longer replaces the backend ready signal. Reset withdraws `mem_req_valid`, aborting an unaccepted transaction. The backend must not queue or commit a withdrawn write later.

The controller also asserts that fetch and data requests never overlap while its arbiter uses `EXCLUSIVE_REQUESTS=1`. Any future controller that permits simultaneous requesters must switch to the general round-robin arbiter mode.

Specification and limitations: [CPU16_MEMORY_BACKEND.md](CPU16_MEMORY_BACKEND.md).

Verification on the prototype branch: [full CPU external-backend run #51750638044](https://github.com/pirateal/MatrixFlow/actions/runs/51750638044) passed 55/55 RTL/synthesis steps and 11/11 Python-reference steps, including four backend wait-state configurations (RF_LAYOUT 0/2 × CPU wait 0/2 × backend wait 2). [Reset-withdrawal run #51751101372](https://github.com/pirateal/MatrixFlow/actions/runs/51751101372) passed all four RF/CPU-wait configurations with backend wait 4. [Yosys internal/external synthesis run #51751389690](https://github.com/pirateal/MatrixFlow/actions/runs/51751389690) passed both backend modes (7/7 steps). These are pre-merge prototype-branch runs; the merged candidate must rerun them.

## Bounded memory-backed CALL/RET stack

The stack grows downward in unified memory, sharing address space with code and ordinary data. Software must reserve the stack region. STACK_TOP defaults to 0xFF and STACK_BOTTOM defaults to 0xE0, providing 32 legal words.

- CALL writes zero-extended PC+1 to MEM[SP], decrements SP and branches only after the write is accepted.
- RET reads MEM[SP+1], branches to the low 8 bits of that word and increments SP only after the read is accepted.
- A 9-bit depth counter distinguishes empty from full. An empty RET or a CALL beyond the configured capacity halts before issuing a memory request and latches debug_stack_fault.
- debug_stack_fault is sticky until reset. The illegal extended-opcode trap latches debug_fault, also sticky until reset.

The nested-call and stack-bound testbenches check return order, memory integrity and the empty/full boundaries at configured memory waits 0, 1 and 3. See [CPU16_CALL_RETURN.md](CPU16_CALL_RETURN.md).

## Optional execute/fetch fusion

PIPELINED_FETCH defaults to zero. When enabled, a completed non-memory instruction requests its successor instruction through the otherwise-idle shared port. A taken branch uses its target; other instructions use PC+1. If the successor fetch is stalled, the controller advances PC to that successor and enters STATE_PREFETCH. In that state instruction_valid is suppressed, the instruction register is held, and the request address remains stable. On acceptance the successor instruction is captured and execution resumes. There is no separate prefetch_pc register or prefetch_pending flag.

Data-memory and stack operations still serialize with instruction fetch: fetch fusion does not create a second memory port and does not overlap a LOAD/STORE/LOADR/STORER/CALL/RET transaction with an instruction fetch. See [CPU16_FETCH_FUSION.md](CPU16_FETCH_FUSION.md).

## Verification evidence

The latest main-branch CPU/RTL audit is [GitHub Actions run #51750278408](https://github.com/pirateal/MatrixFlow/actions/runs/51750278408), on commit `ff2872d639ea740518f260f2b898d5f5128cb4a5`. Both jobs passed: 11 Python-reference steps and all 54 RTL/synthesis steps. The optional external-memory backend and its additional validation are described in the section above.

Coverage includes the independent CPU16 Python reference, Python-to-RTL retirement-state comparison, STORE/CALL reset-abort tests at memory waits 0/1/3, reset during stalled STORE, fault clearing/recovery, stalled FETCH/PREFETCH/CALL/RET reset, stable data-request payloads and exactly-once transaction effects, nested CALL/RET, stack underflow/overflow, direct/indirect memory, self-modifying code, fetch-fusion back-pressure, ALU layouts, carry networks, register-file layouts and Nangate45 mapping sweeps. The Python-to-RTL differential checks PC, HALT, all registers, Z, stack pointer, fault outputs and all 256 memory words after each architectural instruction in 21 configurations.

The run uploads full-CPU and controller mapping reports. Full-CPU mapping results are documented in [FULL_CPU_MAPPING.md](FULL_CPU_MAPPING.md).

## Current limitations

- The CPU is synchronous and single issue; no clockless or asynchronous execution is implemented.
- Only Z is architectural condition state; full NZCV flags are not implemented.
- Multiply/divide, interrupts, privilege modes, a general exception model, byte enables, memory-mapped I/O and cache hierarchy are out of v1 scope.
- The 256 × 16-bit memory is a behavioral inferred array, not a characterized SRAM macro or complete physical memory subsystem.
- Nangate45 Yosys/ABC numbers are pre-layout technology-mapping estimates, not placed-and-routed STA, FPGA fit, silicon area, frequency, power or energy measurements.
- Fetch-fusion savings are workload-specific RTL cycle counts, not physical frequency or wall-clock speedup claims.