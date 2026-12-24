# Shared instruction/data memory (von Neumann bus)

## Purpose

The CPU previously fetched instructions from an external combinational ROM and accessed data through a separate RAM. This module establishes the next architectural boundary: one 256 x 16-bit memory array and one physical request interface used for both instruction fetch and data access.

## Bus

| Signal | Width | Definition |
|---|---:|---|
| `valid` | 1 | Request is active |
| `access_kind` | 1 | 0 = instruction fetch, 1 = data access |
| `write_enable` | 1 | Write request; only permitted for data accesses |
| `address` | 8 | Shared word address |
| `write_data` | 16 | Data write payload |
| `read_data` | 16 | Selected memory word |
| `ready` | 1 | Combinationally equals `valid` |

There is exactly one address and one data path. The interface accepts at most one request at a time. Reads are asynchronous and writes commit on the rising edge. Instruction-fetch writes are blocked. This is a simple zero-wait SRAM-style interface, not a timing-accurate DRAM controller.

## Address-space convention

All 256 locations are 16-bit words. Instruction words and data words share the same physical array and address space. Firmware can be loaded into the array before execution (the testbench models this with initialization); run-time data writes use the same request port. There is no separate instruction ROM inside this module.

The 8-bit CPU's existing PC is word-addressed, so this memory width matches its 16-bit instruction fetch. Data operations currently transfer a full 16-bit word in this memory subsystem; adapting the 8-bit CPU ISA to this shared word interface is a separate integration step.

## Verification

The testbench fetches initialized instruction words, writes and reads data in high addresses, writes a location then fetches that same location, verifies fetch-write protection, and runs deterministic mixed traffic. All transactions pass through the same bus. The single channel means instruction fetch and data access cannot happen concurrently: a processor must sequence them or use a multi-cycle controller.

## Limits and next step

This block proves shared-address-space memory semantics, not yet a complete CPU with unified fetch/load/store sequencing. The next integration stage is a small fetch/decode/execute controller that arbitrates this one port over multiple cycles. Only after that should we compare MatrixFlow multidimensional memory layouts against this conventional inferred-memory baseline using synthesis and timing evidence.


## Shared-port arbitration

The memory array has one physical request channel, so instruction fetch and data access cannot be accepted in parallel. `von_neumann_memory_arbiter` now arbitrates the two requesters using a two-client round-robin policy:

- Instruction fetch is client 0 and is read-only.
- Data access is client 1 and may read or write.
- A lone requester is always selected.
- If both are pending, the arbiter selects the client indicated by its round-robin preference; after an accepted request it prefers the other client.
- Only the selected client's `ready` output is asserted. The unselected client must hold its request and payload until accepted.
- The shared memory remains zero-wait in this experiment. The ready handshake is retained so a later variable-latency memory can stall the requester without changing arbitration policy.

The arbiter testbench checks single-client grants, deferred data writes, one-grant-per-cycle behaviour, alternating service under sustained contention (10 grants each over 20 cycles), and 2,000 deterministic randomized cycles against a reference memory. A back-pressure case now holds both clients for three cycles and verifies that the selected address remains stable, neither client is acknowledged early, and a data write commits only after acceptance. The current design bounds waiting under continuous two-client contention, but does not yet implement a CPU fetch/decode/execute state machine. CPU integration must connect each client-ready signal to the appropriate PC and instruction/data state enables.
