# Integrated 8-bit CPU core

## Purpose

This is the first integrated stored-program datapath. It is a deliberately small, deterministic CPU intended to test the interaction of the PC, register file, decoder/control, and ALU. It is not yet a complete general-purpose processor.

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
| F | HALT | Stop advancing the PC and suppress writes |

For LDI, `rd = instruction[11:9]`. For ALU operations, `rd = [11:9]`, `ra = [8:6]`, and `rb = [5:3]`. Register zero retains the register-file hardwired-zero behaviour; writes to it are ignored.

The zero flag is updated by LDI and ALU operations. Branches are absolute byte-addressed instruction indices. The PC increments by one instruction per non-branch cycle.

## Two state layouts

The parameter `LAYOUT=0` selects conventional word registers and conventional PC storage. `LAYOUT=1` selects the transposed MatrixFlow bit-plane register file and PC storage. Both configurations share the same instruction decode, control and ALU, isolating the effect of state representation.

## Verification program

The RTL test program loads 5 and 7, adds them to produce 12, XORs that result with 12 to set zero, takes a conditional branch over a deliberately incorrect LDI, writes 0x42 to R6, then halts. The testbench checks the expected writeback values, skipped write, PC/halt/flag agreement and continued halt stability.

The testbench is a small integration test, not proof of a full ISA, memory hierarchy, asynchronous operation, or power advantage. The instruction ROM is currently external; the next stage is a defined memory/bus interface and a CPU-level reference simulator.


## First integrated RTL validation

GitHub Actions run 51555084852 passed both the CPU-reference and RTL-simulation jobs. The integration test reports: `PASS: both CPU layouts executed LDI/ADD/XOR/JZ/HALT program in 10 cycles`. It verified the expected R3=12 and R5=0 writebacks, skipped the R6=0xEE instruction after the zero-flag branch, wrote R6=0x42, and held the PC at the HALT instruction. Both state layouts agreed cycle by cycle.

This validates this specific instruction sequence and shared control/ALU implementation. It does not yet constitute exhaustive ISA verification or a performance/energy comparison.
