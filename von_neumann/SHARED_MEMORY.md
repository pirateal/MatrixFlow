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

The arbiter testbench checks single-client grants, deferred data writes, one-grant-per-cycle behaviour, alternating service under sustained contention (10 grants each over 20 cycles), and 2,000 deterministic randomized cycles against a reference memory. A back-pressure case now holds both clients for three cycles and verifies that the selected address remains stable, neither client is acknowledged early, and a data write commits only after acceptance. The current design bounds waiting under continuous two-client contention. The new `von_neumann_cpu_bus_controller` adds the fetch/execute sequencing boundary: it issues an instruction fetch, latches the instruction only when fetch is accepted, holds the instruction during execution, routes an execution-unit data request through the same arbiter, and advances or redirects the PC only when execution completes. A HALT input freezes the controller. The controller is intentionally a bus/sequence shell; the execution unit remains an external interface rather than being confused with the older 8-bit CPU datapath.


## Fetch/execute controller

`von_neumann_cpu_bus_controller` connects the PC, instruction register, execution-unit request interface, round-robin arbiter and shared-memory bus. Its FSM is `FETCH -> EXECUTE -> FETCH`, with a terminal `HALTED` state. The PC is held while an instruction fetch is pending and while the execution unit has not completed its operation. A data request must remain asserted with stable address/write payload until `data_ready`; the controller advances only after `execute_done` and any active data request has been accepted. Branch targets are loaded at the execute boundary.

The controller test program performs a STORE to shared address `0x0A`, LOADs the written word, branches over a deliberately invalid STORE, LOADs again, and halts. The first data transaction is deliberately held for two wait cycles. The test checks that PC, address and write payload remain stable until acceptance, then checks the exact fetch address sequence `0, 1, 2, 4, 5`, one data write, two matching data reads, and stable shared-memory contents. This proves fetch/data sequencing against the shared array, but it is not yet the full MatrixFlow 8-bit ALU/register-file CPU connected to the unified 16-bit bus.
