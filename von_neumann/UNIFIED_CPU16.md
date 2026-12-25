# Integrated 16-bit von Neumann CPU

## Scope

The 16-bit CPU connects a fetch/execute controller, an eight-register execution unit, an ALU, a round-robin memory arbiter and one unified 256 × 16-bit memory. Instruction fetches and data accesses use the same physical request channel. The reference controller is synchronous and keeps the classic fetch-then-execute sequence by default.

## Instruction set

The current compact ISA is specified in [CPU16_ISA.md](CPU16_ISA.md). It includes NOP, LDI, ADD, XOR, AND, OR, direct LOAD/STORE, JMP, JZ, register-indirect LOADR/STORER, memory-backed CALL/RET and HALT. All instructions are 16 bits. The CPU uses eight 16-bit registers; R0 is hardwired to zero. Immediate values, program addresses and data addresses are eight bits.

| Opcode | Mnemonic | Semantics |
|---:|---|---|
| 0 | NOP | No architectural state change. |
| 1 | LDI | R[rd] ← zero-extend(imm8). |
| 2 | ADD | R[rd] ← R[ra] + R[rb]. |
| 3 | XOR | R[rd] ← R[ra] XOR R[rb]. |
| 4 | AND | R[rd] ← R[ra] AND R[rb]. |
| 5 | OR | R[rd] ← R[ra] OR R[rb]. |
| 6 | LOAD | R[rd] ← MEM[address8]. |
| 7 | STORE | MEM[address8] ← R[rd]. |
| 8 | JMP | PC ← target8. |
| 9 | JZ | Branch to target8 when zero flag is set. |
| A | LOADR | R[rd] ← MEM[R[ra][7:0]]. |
| B | STORER | MEM[R[ra][7:0]] ← R[rd]. |
| F | HALT | Enter halted state. |

Zero flag is updated by LDI, arithmetic/logic operations and LOAD/LOADR. Stores and branches do not modify it. R0 ignores writes and always reads as zero.

## Datapath and selectable layouts

The register file provides two asynchronous read ports and one synchronous write port:

- RF_LAYOUT=0 selects conventional word-major storage with variable-index reads.
- RF_LAYOUT=1 selects MatrixFlow bit-plane storage with variable-index reads.
- RF_LAYOUT=2 selects bit-plane storage with shared one-hot decode and masked-OR reads.
- RF_LAYOUT=3 selects word-major storage with shared one-hot decode and masked-OR reads.
- RF_LAYOUT=4 selects the measured AUTO policy: layout 2 without fetch fusion, layout 3 with fetch fusion.

Both layouts preserve the same 112 writable state bits and hardwired-zero R0 behavior. For STORER, read port A supplies source data from rd while read port B supplies the base address from ra.

The ALU is selectable with ALU_LAYOUT:

- 0: native arithmetic reference.
- 1: 4×4 grouped-carry lattice.
- 2: Kogge–Stone-style prefix.
- 3: Brent–Kung group-prefix.
- 4: direct local 4-bit equations with parallel group prefix.

These implementations are combinational datapaths between synchronous state elements. Correctness and synthesis comparisons are in [CPU16_MATRIXFLOW_ALU.md](CPU16_MATRIXFLOW_ALU.md). The ABC timing results are pre-layout estimates, not routed timing or silicon measurements.

## Unified memory and controller

The inferred memory contains 256 words of 16 bits, with asynchronous reads and synchronous writes in the functional model. Instruction fetches are read-only; data accesses may read or write. A two-client arbiter accepts at most one request at a time and uses ready/valid handshakes. LOAD, STORE, LOADR, STORER, CALL and RET hold their requests until accepted.

Direct LOAD/STORE take the address from instruction bits [7:0]. LOADR/STORER take the effective address from the low byte of register ra. LOADR writes the returned word to rd. STORER uses the two register-file read ports in parallel to obtain both the source word (rd) and the address base (ra).


## Memory-backed call stack

The execution unit contains an 8-bit stack pointer initialized to the configurable `STACK_TOP` parameter, which defaults to `8'hFF`. The stack grows downward in the same unified memory as code and data.

- CALL uses the immediate target in instruction bits [7:0]. It writes the zero-extended sequential return address (PC+1) to `MEM[SP]`, decrements SP after the write is accepted, and branches to the target.
- RET reads `MEM[SP+1]`, branches to the low eight bits of that saved word, and increments SP after the read is accepted.

Both operations use the shared-memory ready/valid path, so a memory wait holds the operation and prevents the PC update until the transaction completes. They do not overlap instruction fetch. The current stack pointer is exposed as `debug_stack_pointer`.

The stack shares address space with code and ordinary data. Software must reserve sufficient words and avoid collisions. The current 8-bit stack has no overflow/underflow trap or bounds checking.
## Memory-backed nested CALL/RET

The execution unit includes an 8-bit descending stack pointer. `STACK_TOP` defaults to `8'hFF`. CALL (opcode C) pushes the zero-extended sequential return PC to `MEM[SP]`, decrements SP after the shared-memory write is accepted, then branches to the absolute target in instruction bits [7:0]. RET (opcode D) reads `MEM[SP+1]`, branches to its low eight bits and increments SP after the read is accepted.

The stack shares the unified memory address space with code and data. Both operations use the ordinary data request channel, so a memory wait holds the PC and stack pointer until acceptance. CALL/RET do not overlap instruction fetch and do not change the zero flag. The current SP is exposed as `debug_stack_pointer`. Stack overflow/underflow traps and bounds checks are not implemented.

See [CPU16_CALL_RETURN.md](CPU16_CALL_RETURN.md) and [nested CALL/RET test](rtl/tb_von_neumann_cpu16_call_return.v) for details.

## Optional execute/fetch fusion

PIPELINED_FETCH defaults to 0, retaining the original separate fetch and execute phases. With PIPELINED_FETCH=1, a completed non-memory instruction can fetch its successor during the execute cycle through the otherwise-idle shared port. Sequential addresses and taken branch targets are both supported. If successor fetch is stalled, the controller records the target, holds the current PC and instruction stable, and suppresses instruction_valid so that the completed instruction is not executed twice.

Data-memory and stack operations still serialize with instruction fetch because there is one physical memory port. Fetch fusion does not add a second port or overlap a LOAD/STORE/LOADR/STORER/CALL/RET request with an instruction fetch.

MEMORY_WAIT_CYCLES optionally enables a deterministic ready/valid delay model for RTL experiments; its default is 0. It is not a characterized SRAM, DRAM or cache timing model.

See [CPU16_FETCH_FUSION.md](CPU16_FETCH_FUSION.md) for cycle counts, wait-state sweeps and the controller back-pressure test.

## Verification

The standard integrated program checks ADD/XOR/AND/OR, LDI, direct LOAD/STORE, a taken branch and HALT across ten configurations (two register-file layouts × five production ALU layouts). The test compares PC, halt state, registers and zero flag cycle by cycle.

Additional tests cover:

- **Fetch fusion:** baseline versus four fused combinations of register-file and ALU layouts.
- **Instruction mixes:** ALU-heavy, taken-branch-heavy, mixed taken/not-taken branch and LOAD/STORE-heavy programs.
- **Memory wait states:** the same workload sweep at 0, 1 and 3 configured wait cycles.
- **Generated program:** a deterministic 40-instruction mixed program compares final state and all 256 memory words.
- **Indirect memory:** LOADR/STORER tests use R0, R1 and R7 as base registers; baseline and fused results compare all memory words.
- **Nested subroutines:** CALL/RET push and pop two return addresses; the test verifies both stack words, the final SP, register results and complete memory equivalence at 0, 1 and 3 wait cycles.
- **Self-modifying code:** STORER replaces instruction words that have already executed; a later JMP fetches and executes the modified words from unified memory.
- **Nested subroutines:** two CALL levels push two return PCs; RET unwinds them and restores SP at memory waits of 0, 1 and 3 cycles.
- **Back-pressure:** a branch-target fetch is deliberately stalled; the controller must hold the PC, request and current instruction stable and must not repeat execution.

GitHub Actions run [#290](https://github.com/pirateal/MatrixFlow/actions/runs/51596866275) passed the full RTL and CPU-reference workflow, including self-modifying-code tests at all three wait settings.

## Current limitations

- Eight 16-bit registers; R0 is hardwired to zero.
- 8-bit word addresses and 16-bit memory words.
- No multiply/divide, full NZCV flags, interrupts, privilege modes, general exception model, byte enables or memory-mapped I/O specification yet.
- No instruction cache, data cache or cache-coherence machinery.
- The shared-memory RTL is a functional inferred-array model, not a timing-closed physical SRAM subsystem.
- Fetch-fusion results are cycle counts for specified RTL programs, not measured clock-frequency, area, power or silicon-speed gains.
- The CPU remains synchronous; no clockless behavior is claimed.
