# Four-bank memory bus experiment

## Architecture

This experiment adds an explicit request interface in front of four 16 x 8-bit banks (64 bytes total).

| Signal | Width | Meaning |
|---|---:|---|
| `valid` | 1 | A request is being presented |
| `write_enable` | 1 | Request is a write when valid is high; otherwise it is a read |
| `address` | 6 | `[5:4]` selects one of four banks; `[3:0]` selects a word |
| `write_data` | 8 | Data written on an accepted write |
| `read_data` | 8 | Asynchronous data from the selected bank |
| `ready` | 1 | Combinationally equals `valid`; every valid request is accepted without wait states |

A write commits at the rising clock edge when `valid && write_enable` is true. A read is combinational. This is a deliberately simple zero-wait, single-request bus: it has no queue, burst support, outstanding transactions, arbitration, or independent read/write ports. The requester must keep address and control stable through the accepting rising edge.

## Storage organizations

`LAYOUT=0` instantiates four conventional word-oriented RAMs. `LAYOUT=1` instantiates four dynamic bit-plane RAMs. Both have identical 64 x 8-bit capacity and bus semantics. The bank decoder enables exactly one bank for writes; the upper two address bits select the read bank.

The module is a memory subsystem experiment, not yet a CPU integration or a shared instruction/data von Neumann bus. The CPU's instruction ROM remains external and its existing LOAD/STORE encoding still addresses only its 16-byte local RAM.

## Verification

The testbench initializes all 64 locations, writes patterns at every bank boundary (0, 15, 16, 31, 32, 47, 48, 63), reads the full address space, runs 5,000 deterministic mixed transactions, then performs a final full sweep. Word and bit-plane organizations are checked against the same software-style expected array. Each request checks zero-wait ready behaviour and the two implementations' read agreement.

The RTL simulation result is recorded in the GitHub Actions run linked from the branch once CI completes.

## Engineering interpretation

Banking creates a clean address hierarchy and a natural place to add bank-local structures later. It does not create parallel memory bandwidth: this interface accepts at most one request per cycle, and all banks share one request/address/data interface. Parallel bank access would require multiple ports or multiple independent request channels, with explicit conflict and arbitration semantics.

The prior 16 x 8 RAM synthesis experiment showed that bit-plane transposition can prevent generic memory inference. The banked experiment therefore keeps the conventional and bit-plane implementations selectable and treats synthesis results—not the MatrixFlow label—as the deciding evidence.
