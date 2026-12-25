# MatrixFlow 16-bit CPU — memory-backed CALL/RET stack

## Architecture

The 16-bit CPU uses a descending stack in the same 256 × 16-bit unified memory that holds instructions and ordinary data. The execution unit owns an 8-bit stack pointer, initialized from the `STACK_TOP` parameter (default `8'hFF`). The current stack pointer is exposed through the CPU's `debug_stack_pointer` output.

The stack pointer identifies the next free location. Return addresses are stored as zero-extended 8-bit word addresses in 16-bit memory words.

## Instruction semantics

| Opcode | Mnemonic | Operation |
|---:|---|---|
| C | CALL | `MEM[SP] ← zero_extend(PC+1)`; `SP ← SP-1`; `PC ← target8`. |
| D | RET | `PC ← MEM[SP+1][7:0]`; `SP ← SP+1`. |

CALL uses the low eight bits of the instruction as an absolute target address. RET has the fixed encoding `16'hD000`.

Example with the default stack top:

1. First CALL writes its sequential return PC to `MEM[0xFF]`, then moves SP to `0xFE`.
2. A nested CALL writes its return PC to `MEM[0xFE]`, then moves SP to `0xFD`.
3. First RET reads `MEM[0xFE]` and moves SP to `0xFE`.
4. Second RET reads `MEM[0xFF]` and moves SP back to `0xFF`.

This gives last-in/first-out behavior for nested calls. CALL and RET do not update the zero flag.

## Shared-memory protocol

Both operations assert the execution unit's ordinary `data_valid` request. CALL asserts `data_write_enable` and supplies the sequential return PC as write data. RET issues a read from `SP+1` and uses the returned word as the branch target.

The stack pointer changes only on the accepted data transaction (`data_ready`). While memory is applying back-pressure, the stack pointer, operation address and write payload remain stable. The controller does not change PC until the transaction completes. Because the CPU has one physical memory port, CALL/RET cannot overlap successor instruction fetch; `PIPELINED_FETCH=1` only overlaps fetch with non-memory instructions.

## Verification

Testbench: [tb_von_neumann_cpu16_call_return.v](rtl/tb_von_neumann_cpu16_call_return.v).

The program performs two nested calls:

- Main loads R1, calls subroutine A, stores the computed result and halts.
- Subroutine A loads R2, calls subroutine B, adds R1+R2 into R3, then returns.
- Subroutine B loads R4 and returns.

The test runs one baseline CPU and four fused variants: conventional/MatrixFlow register-file layouts crossed with native/hybrid ALUs. It verifies:

- PC returns to the mainline HALT instruction.
- Both stack words contain the expected return PCs (`MEM[0xFF]=0x0002`, `MEM[0xFE]=0x000A`).
- SP returns to `0xFF` after both RET operations.
- R1=`0x0010`, R2=`0x0020`, R3=`0x0030`, R4=`0x0005`.
- The caller stores `0x0030` at data address `0x80`.
- The full 256-word memory image matches between baseline and all fused variants.

Run [#304](https://github.com/pirateal/MatrixFlow/actions/runs/51598629993) passed the complete CPU-reference and RTL workflow, including the nested CALL/RET test at all three configured memory latencies:

| Memory wait | Baseline cycles | Fused cycles | Cycles saved |
|---:|---:|---:|---:|
| 0 | 20 | 16 | 4 |
| 1 | 35 | 31 | 4 |
| 3 | 65 | 61 | 4 |

The four-cycle saving corresponds to four register-only instructions whose successor fetch is overlapped. The two CALL and two RET operations still serialize on the shared port.

## Limits

- The stack shares address space with code and data. Software must reserve its stack region and avoid collisions.
- The legal stack range is configurable with `STACK_TOP` and `STACK_BOTTOM`. Defaults are `0xFF` and `0xE0`, giving 32 words. A 9-bit depth counter detects an empty-stack RET and a full-stack CALL before either can issue a memory transaction. The fault is latched on `debug_stack_fault` until reset. After 32 accepted pushes, SP is `0xDF` (one below the legal range); a further CALL faults without writing there.
- [Stack-bound testbench](rtl/tb_von_neumann_cpu16_stack_bounds.v) compares the baseline with MatrixFlow register-file variants, checks the complete memory image, and runs at configured waits 0, 1 and 3.
- CALL/RET store and restore only an 8-bit word PC; the memory word is zero-extended to 16 bits.
- There is no separate call stack RAM or second memory port.
- This remains synchronous RTL; no clockless behavior is claimed.