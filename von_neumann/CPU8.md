# Integrated 8-bit CPU core

## Purpose

This is a small deterministic stored-program CPU used to validate the interaction of the program counter, register file, instruction decoder/control, ALU, and data memory. It is an engineering reference, not yet a general-purpose processor.

## Instruction format

Each instruction is 16 bits. Instructions are supplied by an external combinational ROM indexed by the 8-bit PC.

| Opcode | Mnemonic | Encoding / operation |
|---|---|---|
| 1 | LDI | `rd = instruction[7:0]` |
| 2 | ADD | `rd = ra + rb` |
| 3 | XOR | `rd = ra ^ rb` |
| 4 | AND | `rd = ra & rb` |
| 5 | OR | `rd = ra | rb` |
| 6 | JMP | `PC = instruction[7:0]` |
| 7 | JZ | Branch to instruction[7:0] if the zero flag is set |
| 8 | LOAD | `rd = data_memory[instruction[3:0]]` |
| 9 | STORE | `data_memory[instruction[3:0]] = register[rd]` |
| F | HALT | Stop advancing the PC and suppress writes |

For LDI, `rd = instruction[11:9]`. For ALU operations, `rd = [11:9]`, `ra = [8:6]`, and `rb = [5:3]`. For LOAD, the destination is `[11:9]` and the data-memory address is `[3:0]`. For STORE, the source register is `[11:9]` and the data-memory address is `[3:0]`. Register zero retains the register-file hardwired-zero behaviour; writes to it are ignored.

The zero flag is updated by LDI, ALU operations and LOAD. Branches are absolute byte-addressed instruction indices. The PC increments by one instruction per non-branch cycle.

## Data-memory interface

The CPU includes a 16 x 8-bit data RAM with asynchronous read and synchronous write. STORE asserts the memory write enable for the active instruction and writes the selected register value at the rising edge. LOAD selects the addressed memory value combinationally and writes it into the destination register at the rising edge. The RAM has no reset; software must initialize a location before reading it.

The `MEM_LAYOUT` parameter selects conventional word storage (`0`) or MatrixFlow dynamic bit-plane storage (`1`). The separate RAM synthesis experiment found that the conventional representation maps to an inferred memory in generic Yosys while the bit-plane variants expand into logic. The MatrixFlow memory option is therefore an equivalence experiment, not a claim of implementation advantage.

## Two state layouts

The parameter `LAYOUT=0` selects conventional word registers and conventional PC storage. `LAYOUT=1` selects the transposed MatrixFlow bit-plane register file and PC storage. Both configurations share instruction decode, control and ALU. `MEM_LAYOUT` independently selects the data-memory implementation.

## Verification programs

The original CPU integration program loads constants, adds, XORs, takes a zero-flag branch over a deliberately incorrect instruction, and halts. It checks expected writebacks, skipped write, PC/flag agreement and halt stability.

The LOAD/STORE integration program executes:
1. Load `0xA5` into R1 and store it at data address 3.
2. Clear R1 and load address 3 into R2, expecting `0xA5`.
3. Store `0x5A` from R3 at address 15 and load it into R4.
4. XOR R2 and R4 to produce `0xFF`, then XOR with `0xFF` to produce zero.
5. Take JZ over a deliberately incorrect LDI and halt.

The dedicated testbench runs three configurations side by side: conventional CPU and RAM; MatrixFlow state with conventional RAM; and MatrixFlow state with MatrixFlow bit-plane RAM. It compares their control and writeback behaviour cycle by cycle and checks the loaded values and stores.

## Limitations

The instruction ROM remains external. Data memory is a small single-port array, with no wait states, cache, bus arbitration, interrupts, stack, or memory-mapped I/O. The testbench validates this program and these configurations; it is not exhaustive proof of the ISA. Generic synthesis counts are not physical area, timing, routing, or power measurements. No clockless or energy advantage is claimed.

## LOAD/STORE integration validation

GitHub Actions run 51559928705 passed the full RTL simulation and CPU-reference jobs. The new memory program reports:

`PASS: conventional CPU, MatrixFlow-state CPU, and MatrixFlow-memory CPU passed LOAD/STORE/ALU/branch/HALT in 14 cycles`

The test runs three configurations in parallel:
- Conventional register file, PC and conventional RAM.
- MatrixFlow register file and PC with conventional RAM.
- MatrixFlow register file and PC with MatrixFlow bit-plane RAM.

It verifies two stores, two loads (`R2=0xA5`, `R4=0x5A`), downstream XOR results (`R5=0xFF`, `R7=0x00`), a taken zero-flag branch, skipped bad instruction, and stable HALT. Control, PC, register writeback and memory-write signals are compared cycle by cycle. This is a directed integration test; exhaustive address/data and instruction verification remain future work.


## Banked memory bus and indirect addressing

The CPU can optionally instantiate the four-bank, 64-byte memory subsystem using `MEM_BANKED=1`. The memory bus is a single zero-wait request channel. The 6-bit address maps as `[5:4] = bank` and `[3:0] = word within bank`. Direct `LOAD` and `STORE` instructions retain their existing 4-bit address encoding and therefore access bank 0.

Two register-indirect operations expose the full banked address space:

| Opcode | Mnemonic | Operation |
|---|---|---|
| A | LOADR | `rd = memory[register[ra][5:0]]` |
| B | STORER | `memory[register[ra][5:0]] = register[rd]` |

For these instructions, `[11:9]` selects the destination/source register and `[8:6]` selects the register holding the byte address. The CPU uses its second register-file read port for the address while the first read port supplies STORE data. Since the current memory bus is zero-wait, the CPU does not insert wait cycles. A future variable-latency memory must add explicit stall/ready handling before it can be safely connected.

The banked integration test runs three CPU configurations: conventional register/PC state with conventional banked RAM; MatrixFlow register/PC state with conventional banked RAM; and MatrixFlow state with MatrixFlow bit-plane banked RAM. It writes and reads addresses 3 and 48 (bank 0 and bank 3), checks store addresses/data, checks loaded values and downstream ALU results, and verifies branch and HALT behaviour. This test is intended to prove address routing and layout equivalence, not increased parallel bandwidth.
