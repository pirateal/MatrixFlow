# Integrated 16-bit von Neumann CPU

## Scope

This milestone joins the shared-memory fetch/execute controller to a real execution unit and one 256 x 16-bit memory. Instruction fetches and data LOAD/STORE requests use the same arbitrated physical port. Unlike the earlier controller-only test, this test executes register writes and ALU operations in the datapath.

## Instruction format

All instructions are 16 bits. Opcode is bits [15:12], destination/source register is [11:9], first source register is [8:6], and second source register is [5:3]. R0 is hardwired to zero and ignores writes.

| Opcode | Instruction | Semantics |
|---|---|---|
| 0 | NOP | No state change |
| 1 | LDI | R[rd] = zero-extended immediate [7:0] |
| 2 | ADD | R[rd] = R[ra] + R[rb] |
| 3 | XOR | R[rd] = R[ra] XOR R[rb] |
| 4 | AND | R[rd] = R[ra] AND R[rb] |
| 5 | OR | R[rd] = R[ra] OR R[rb] |
| 6 | LOAD | R[rd] = shared_memory[[7:0]] |
| 7 | STORE | shared_memory[[7:0]] = R[rd] |
| 8 | JMP | PC = [7:0] |
| 9 | JZ | If zero flag is set, PC = [7:0] |
| F | HALT | Stop instruction sequencing |

The low eight bits are immediate data/address for LDI, LOAD, STORE and branch instructions. This is a deliberately small demonstrator ISA, not yet the earlier 8-bit CPU's ISA or a production instruction set.

## Datapath and bus behaviour

von_neumann_cpu16 instantiates the bus controller, the execution unit and the shared 256 x 16 memory. The execution unit uses a selectable 8 x 16 register file, an ALU, zero flag, branch logic and data request generation. RF_LAYOUT=0 selects conventional word-major storage; RF_LAYOUT=1 selects the MatrixFlow 16-plane by 7-register transpose. ALU_LAYOUT=0 selects native RTL arithmetic; ALU_LAYOUT=1 selects the 4x4 grouped carry-lattice candidate. Both store the same 112 writable state bits and preserve hardwired-zero R0. The CPU test runs all four RF_LAYOUT/ALU_LAYOUT combinations side by side and compares PC, halt, register state and zero flag cycle by cycle. LOAD and STORE requests remain asserted until the arbiter acknowledges them; the controller advances the PC only after the request completes.

The integrated top currently connects the zero-wait memory implementation. The separate controller test exercises a delayed data-memory response and verifies request stability during back-pressure.

## Verification

The test program loads two operands, adds them, stores the result to shared address 0x80, clears a register, reloads the stored result, performs XOR operations including a zero result, takes a conditional branch over a deliberately incorrect LDI, and halts. The test checks every register, the stored memory word, zero flag and final PC.

## Current limitations

- Eight general-purpose registers, 16 bits each; R0 is constant zero.
- Immediate values and data addresses are limited to eight bits.
- No interrupts, stack, byte enables, exceptions, privilege modes or cache.
- Shared memory is an asynchronous-read, synchronous-write inferred array with zero-wait ready. It is a functional model, not a timing-closed physical SRAM subsystem.
- Datapath is conventional RTL at this stage. MatrixFlow multidimensional state/logic alternatives must be separately tested against this reference.
- Simulation proves tested functional behaviour, not clockless operation, speed, power or silicon area.


The integrated program stores its data at address 0x80, outside the instruction sequence. This is intentional: in a von Neumann machine, a STORE to an address holding code modifies that instruction. An earlier test placement at 0x0A correctly overwrote the HALT word, and the CPU continued executing the changed memory contents; the regression now avoids that collision while preserving the unified address space.


The ALU candidate is independently checked against the native reference for directed carry-boundary patterns and 50,000 deterministic randomized ADD/XOR/AND/OR cases. CI also gathers generic Yosys statistics for all four CPU parameter combinations. Those counts are structural proxies only, not mapped timing, physical area or power.
