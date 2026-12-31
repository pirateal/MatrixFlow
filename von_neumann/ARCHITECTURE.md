# Architecture: classical stored-program computer → MatrixFlow

## 1. Reference machine

Start with a deliberately small, explicit machine:
- 8-bit data word and 8-bit address space (256 byte-addressable locations)
- Program and data share one memory: the defining stored-program / von Neumann property
- 8-bit accumulator A and general register B
- 8-bit program counter PC, instruction register IR and status register FLAGS
- A deterministic fetch → decode → execute → retire reference sequence
- A documented instruction encoding and precise state-transition semantics

This small machine is not intended to compete with a modern CPU. It is a complete laboratory model whose behaviour can be exhaustively tested.

## 2. Classical block diagram

```text
                 +----------------------+
                 |     Main Memory      |
                 | instructions + data  |
                 +----------+-----------+
                            |
                   address / data / control
                            |
        +-------------------+-------------------+
        |                                       |
+-------v--------+                       +------v-------+
| Fetch / Decode |                       | Load / Store |
| PC, IR, control|                       | bus interface|
+-------+--------+                       +------+-------+
        |                                       |
        +-------------------+-------------------+
                            |
                    +-------v-------+
                    | Register File |
                    | A, B, FLAGS   |
                    +-------+-------+
                            |
                    +-------v-------+
                    |      ALU      |
                    | add / logic   |
                    +---------------+
```

## 3. Component-by-component MatrixFlow hypotheses

| Classical component | Exact behaviour to preserve | MatrixFlow research representation |
|---|---|---|
| Memory | Address → stored word; writes update selected location | Address/decode planes, multidimensional cell array, explicit read/write state |
| PC | Increment, load branch target, reset | State vector with conditional transition |
| IR | Holds fetched instruction | Instruction-field tensor / packed nibbles |
| Decoder | Maps opcode and fields to control signals | Boolean/FP4 truth-table lattice; verify one-hot or explicitly encoded outputs |
| Register file | Read/write selected register | Register × bit-plane × lane tensor |
| ALU | Exact modular arithmetic and flags | Boolean algebra, GF(2) bit planes, Z16/nibble arithmetic and carry network |
| Control unit | Orders micro-operations and handles conditions | Dependency graph / event-driven transition network |
| Bus | Address, data, read/write and arbitration semantics | Typed multidimensional pathways with explicit ownership and validity |
| Cache | Correct coherence/ordering relative to memory | Set/way/tag lattices; locality-aware representation |
| I/O | Observable reads/writes and device side effects | Peripheral state machines and event channels |
| Interrupts | Defined priority, masking and return semantics | Event arbitration and saved architectural state |

These are candidate encodings, not assumed wins. We will benchmark alternative layouts rather than force every block into one tensor shape.

## 4. MatrixFlow state model

Represent machine state as a structured collection of tensors rather than one symmetric matrix. Candidate axes include:

- component / functional unit
- register or memory-cell index
- bit position or FP4 nibble
- control/state plane
- time or event generation (only where needed for the reference trace)
- lane / parallel operation

The first implementation should make the mapping transparent and reversible. Use explicit dimensions and metadata; do not silently flatten away semantic axes.

For a byte, split into high and low nibbles:
[
x = 16x_H + x_L,quad x_H,x_L in {0,ldots,15}.
]
Boolean logic can be represented by bit planes. Arithmetic must preserve carries between nibbles; independent FP4 operations are not automatically equivalent to byte arithmetic.

## 5. ALU as the first silicon-scale target

Build and verify:
1. NOT, AND, OR, XOR
2. half-adder and full-adder
3. 4-bit ripple carry
4. 8-bit add/subtract with carry, zero, negative and overflow semantics
5. shifts and comparisons

For each operation compare:
- scalar Python reference
- bit-plane / GF(2) representation
- FP4/nibble lattice
- multidimensional MatrixFlow layout

Exhaustively test all 256 × 256 input pairs for 8-bit add/subtract and all control combinations. Then compare area proxies, operation count, memory traffic and latency. A logical truth-table representation alone does not imply fewer physical gates.

## 6. Clocked versus event-driven

Keep the conventional clocked reference as the golden model. Later, prototype local events:
- a state element changes only when its input/enable conditions require it;
- changes propagate through dependent nodes;
- request/acknowledge handshakes establish completion;
- a completion detector identifies quiescence.

A software event queue is only a simulation of scheduling. A physical asynchronous circuit must address hazards, metastability, arbitration, deadlock/livelock, bounded completion and timing closure. No global clock is not the same as no delay or no energy.

## 7. Circuit-design boundary

When moving toward integrated circuits, each MatrixFlow block needs a realizable mapping:
- state elements and retention
- combinational logic / local nonlinear couplers
- wires, fanout and interconnect capacitance
- clock or local handshake network
- memory cells and peripheral interfaces
- reset, test, scan and fault handling
- physical area, leakage, dynamic power and thermal limits

The first hardware deliverable should be synthesizable RTL for a small ALU or register file, with the MatrixFlow model and RTL producing identical outputs. FPGA prototyping precedes any custom silicon claims.
