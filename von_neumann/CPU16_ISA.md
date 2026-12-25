# MatrixFlow 16-bit von Neumann CPU — instruction set

## Machine model

The core is a 16-bit, single-issue, stored-program CPU with an 8-bit word address. Its unified memory contains 256 words × 16 bits. Instruction fetch and data access share one physical memory port through the round-robin arbiter.

The register file contains eight 16-bit registers:

- **R0** is hardwired to zero; writes to it are ignored.
- **R1–R7** are general-purpose registers.
- The register file provides two asynchronous read ports and one synchronous write port. `RF_LAYOUT=0..3` selects four measured physical layouts: conventional word-major, bit-plane mux, bit-plane one-hot masked-OR, and word-major one-hot masked-OR. `RF_LAYOUT=4` selects the measured AUTO policy: layout 2 without fetch fusion or layout 3 with fetch fusion.

All immediate and register-indirect data addresses and stack return PCs are 8-bit word addresses. Indirect operations use the low eight bits of their base register. LDI zero-extends its 8-bit immediate to 16 bits.

## Instruction formats

Every instruction is one 16-bit word.

| Format | Bits | Meaning |
|---|---|---|
| Opcode | [15:12] | Operation code |
| Destination/source register | [11:9] | `rd` |
| Register A | [8:6] | `ra` |
| Register B | [5:3] | `rb` |
| Reserved / sub-opcode | [2:0] | Canonical R-type arithmetic encoding uses zero for opcodes 2–5; current RTL ignores these bits for those opcodes. Opcode E uses them as the extended-operation selector. |
| Immediate/address | [7:0] | 8-bit value for LDI, direct memory, JMP, JZ or CALL |
| Indirect reserved | [5:0] | Reserved for LOADR/STORER |

Canonical R-type arithmetic encoding is `{opcode, rd, ra, rb, 3'b000}`. Canonical direct memory and LDI encoding is `{opcode, rd, 1'b0, imm8_or_address8}`. Canonical register-indirect encoding is `{opcode, rd, ra, 6'b0}`. JMP/JZ/CALL use the low eight bits as an absolute target address. RET is canonically encoded as `16'hD000`.

The present RTL decodes these operations primarily by opcode and the fields they consume: unused/reserved bits are ignored rather than trapped. Software and generated programs should use the canonical zero-filled encodings. The only currently defined illegal-instruction trap is opcode E with sub-opcode 4–7.

## Operations

The independent instruction-level Python reference is implemented in [reference/cpu16.py](reference/cpu16.py), with focused unit tests in [reference/test_cpu16.py](reference/test_cpu16.py). It models architectural instruction effects and stack/fault state; it is not a cycle-accurate bus or fetch-fusion model.

| Opcode | Mnemonic | Operation |
|---:|---|---|
| 0 | NOP | No architectural state change; advance to the next instruction. |
| 1 | LDI | `R[rd] ← zero_extend(imm8)`. |
| 2 | ADD | `R[rd] ← R[ra] + R[rb]` (16-bit result). |
| 3 | XOR | `R[rd] ← R[ra] XOR R[rb]`. |
| 4 | AND | `R[rd] ← R[ra] AND R[rb]`. |
| 5 | OR | `R[rd] ← R[ra] OR R[rb]`. |
| 6 | LOAD | `R[rd] ← MEM[address8]`. |
| 7 | STORE | `MEM[address8] ← R[rd]`. |
| 8 | JMP | `PC ← target8`. |
| 9 | JZ | If the zero flag is set, `PC ← target8`; otherwise advance normally. |
| A | LOADR | `R[rd] ← MEM[R[ra][7:0]]`. |
| B | STORER | `MEM[R[ra][7:0]] ← R[rd]`. |
| C | CALL | Push `PC+1` to the memory stack and branch to `target8`. |
| D | RET | Pop a return PC from the memory stack and branch to it. |
| E | Extended | `instruction[2:0]` selects SUB, SHL, SHR or CMP; other sub-opcodes are illegal. |
| F | HALT | Enter the halted state. |

The zero flag is updated by LDI, ADD/XOR/AND/OR, SUB/SHL/SHR/CMP and LOAD/LOADR. Stores, JMP, JZ, CALL and RET do not modify it. JZ tests the most recent zero-flag value.

### Direct versus register-indirect memory

Direct LOAD/STORE obtains the effective address from instruction bits [7:0]. LOADR/STORER obtains the effective address from the low byte of register `ra`.

For LOADR, the register file's first read port selects `ra`; the returned value supplies the address, and the memory response is written to `rd`.

For STORER, the first read port selects the data-source register `rd`, while the second read port selects the address register `ra`. This permits the 16-bit source value and the 8-bit effective address to be read in parallel. The data request remains asserted until the shared-memory arbiter accepts it.

## Memory-backed call stack

CALL (opcode C) uses the low eight instruction bits as an absolute target. On an accepted CALL, the CPU writes the zero-extended sequential return address (`PC+1`) to `MEM[SP]`, decrements the stack pointer and branches to the target.

RET (opcode D, fixed encoding `16'hD000`) reads `MEM[SP+1]`, uses its low byte as the return PC and increments the stack pointer after the read is accepted. The stack pointer therefore identifies the next free location in a descending stack.

The default `STACK_TOP` is `8'hFF`. The first CALL writes word `0xFF`; a nested CALL writes word `0xFE`; RET unwinds these entries in reverse order. The stack is in unified memory alongside instructions and data. Software must reserve its stack region. The RTL tracks stack depth and traps both empty-stack RET and full-stack CALL before issuing a memory transaction. The default legal stack range is `0xE0..0xFF` (32 words); `debug_stack_fault` latches the violation.

CALL/RET use the shared-memory data ready/valid handshake and serialize with instruction fetch. They do not update the zero flag. The current stack pointer is exposed on the CPU's `debug_stack_pointer` output.

See [CPU16_CALL_RETURN.md](CPU16_CALL_RETURN.md) for the design and nested-call validation.

## Reset behavior

Reset is synchronous. On a reset edge the controller returns to FETCH at PC 0, the register file and execution-unit state reset, Z returns to 1, stack/fault state clears, and the wait-state counter resets. Unified memory is not cleared. A data write is inhibited on any reset edge, so an otherwise-ready STORE or CALL stack push is aborted rather than committed while the CPU state resets. The dedicated reset-abort regression verifies STORE and CALL at configured waits 0, 1 and 3.

## Shared-memory protocol and fetch fusion

LOAD, STORE, LOADR, STORER, CALL and RET use the same shared-memory data-request path. The execution unit holds its operation and register operands while `data_ready` is low. The CPU advances only after the request is accepted.

With `PIPELINED_FETCH=1`, a completed non-memory instruction can fetch its successor through the otherwise-idle shared memory port during the execute cycle. A pending successor fetch suppresses `instruction_valid`, preventing the completed instruction from executing twice. The controller holds the branch target or sequential PC and the current instruction until the fetch is accepted.

A LOAD/STORE/LOADR/STORER/CALL/RET transaction occupies the single memory port, so its successor instruction cannot be fetched concurrently. The option defaults to `PIPELINED_FETCH=0` for compatibility; the original fetch-then-execute path remains available.

`MEMORY_WAIT_CYCLES` is an optional deterministic ready/valid delay model used by RTL tests. It defaults to zero and is not a model of a characterized SRAM, DRAM or cache.


### Extended arithmetic (opcode E)

Opcode E uses the normal three-register fields plus the low three bits as a sub-opcode. The destination field is ignored by CMP. Shift counts use the low four bits of the second source register.

| Encoding | Operation | Architectural effect |
|---:|---|---|
| E...000 | SUB | `R[rd] ← R[ra] - R[rb]` (16-bit modular result). |
| E...001 | SHL | `R[rd] ← R[ra] << R[rb][3:0]` (logical left shift). |
| E...010 | SHR | `R[rd] ← R[ra] >> R[rb][3:0]` (logical right shift). |
| E...011 | CMP | Set Z when `R[ra] == R[rb]`; do not write a general register. |

SUB, SHL and SHR update Z from their 16-bit result. CMP updates Z from equality. The current architectural condition state remains the single zero flag; carry, negative and signed-overflow flags are not yet implemented. Sub-opcodes 4–7 are illegal instructions: the CPU halts and latches `debug_fault`. `debug_stack_fault` latches an invalid CALL/RET stack-bound operation; `debug_fault` latches illegal instructions.

## Verification

- Five production ALU layouts are compared against an independent result for directed cases and 50,000 deterministic randomized vectors.
- The full CPU program covers ADD, XOR, AND, OR, direct LOAD/STORE, taken and not-taken branches, and HALT across the conventional and MatrixFlow register-file layouts and five production ALU layouts.
- The fetch-fusion workload sweep covers ALU-heavy, taken-branch-heavy, mixed taken/not-taken branch and LOAD/STORE-heavy programs at 0, 1 and 3 configured memory wait cycles.
- A deterministic 40-instruction mixed program compares baseline and four fused variants, including all registers, the zero flag, PC and all 256 memory words.
- A dedicated indirect-memory program stores and reloads through two register-held addresses. It runs the baseline and four fused CPU configurations at 0, 1 and 3 wait cycles and checks all architectural results and all memory words.

GitHub Actions run [#280](https://github.com/pirateal/MatrixFlow/actions/runs/51595419498) passed the complete RTL and CPU-reference workflow, including the new LOADR/STORER tests.

Indirect test cycle counts:

| Memory wait | Baseline | Fused |
|---:|---:|---:|
| 0 | 34 | 26 |
| 1 | 59 | 51 |
| 3 | 109 | 101 |

The eight-cycle difference is one fetch/execute boundary removed for each of the eight LDI instructions in the 17-instruction program. All eight indirect data operations still serialize with instruction fetch on the single shared port.

## Nested CALL/RET verification — run #304

The nested-call testbench [tb_von_neumann_cpu16_call_return.v](rtl/tb_von_neumann_cpu16_call_return.v) performs two nested calls and verifies both return addresses, the final stack pointer, register results, the caller's store result and the complete 256-word memory image across the baseline and four fused CPU variants.

Run [#304](https://github.com/pirateal/MatrixFlow/actions/runs/51598629993) passed its early CALL/RET RTL gate at memory waits of 0, 1 and 3 cycles:

| Memory wait | Baseline cycles | Fused cycles |
|---:|---:|---:|
| 0 | 20 | 16 |
| 1 | 35 | 31 |
| 3 | 65 | 61 |

## Current scope

The ISA now includes SUB, logical shifts, equality compare and a defined illegal extended-opcode trap. Stack overflow/underflow are trapped using `STACK_TOP`/`STACK_BOTTOM`, exposed through `debug_stack_fault`. Remaining architectural extensions are multiply/divide, full NZCV condition codes, interrupts, privilege modes, a general exception model, byte enables and a memory-mapped I/O specification.

## Unified-memory self-modifying code — run #290

A directed CPU program verifies that data writes to words previously used as instructions are visible to later instruction fetches. The program constructs two replacement instruction words using ADD operations: `0x1000` (LDI R0,0) and `0xF000` (HALT). It uses STORER to overwrite instruction words 0 and 1 after those original words have already executed, then executes JMP 0 and must fetch and execute the replacement instructions from the same unified memory.

GitHub Actions run [#290](https://github.com/pirateal/MatrixFlow/actions/runs/51596866275) passed in the baseline controller and all four fused CPU layouts at each memory wait setting:

| Memory wait | Baseline cycles | Fused cycles | Cycles saved |
|---:|---:|---:|---:|
| 0 | 42 | 24 | 18 |
| 1 | 65 | 47 | 18 |
| 3 | 111 | 93 | 18 |

The test checks the final PC, halt state, registers, zero flag, both modified instruction words and the full 256-word memory image. This verifies the intended stored-program behavior in this RTL model: a later instruction fetch sees a data write to the same address space. There is no instruction cache in this CPU, so cache invalidation is not part of this test.
