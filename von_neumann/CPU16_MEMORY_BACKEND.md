# CPU16 external unified-memory backend interface

## Purpose

The integrated CPU can use either the original internal inferred 256 × 16-bit memory or an external memory backend. The internal array remains the default, preserving existing simulations and instruction/data image loading. An external SRAM wrapper, FPGA BRAM controller or memory controller can be selected with `USE_EXTERNAL_MEMORY=1`.

## Top-level ports

| Port | Direction | Width | Meaning |
|---|---|---:|---|
| `mem_req_valid` | output | 1 | Request is active and presented to the backend. |
| `mem_req_access_kind` | output | 1 | 0 = instruction fetch; 1 = data access. |
| `mem_req_write_enable` | output | 1 | Data write request; only meaningful when access kind is 1. |
| `mem_req_address` | output | 8 | Word address, 0–255. |
| `mem_req_write_data` | output | 16 | Write payload. |
| `mem_req_ready` | input | 1 | Backend accepts the active request on the rising edge when valid is also high. |
| `mem_rsp_read_data` | input | 16 | Read value presented for the request and sampled on the acceptance edge. |

The CPU has one outstanding transaction at a time. The backend must complete the transfer represented by `valid && ready` on a rising edge. Instruction fetches are read-only. A write occurs only when `mem_req_valid && mem_req_ready && mem_req_access_kind && mem_req_write_enable` is true.

## Timing contract

```text
             request fields stable
mem_req_valid  ____/^^^^^^^^^^^^^^^^^^^^\____
mem_req_ready  ____________/^^^^^^^^\________
accept edge    _________________|_____________
mem_req_address   ----< held address >--------
mem_req_write_data ----< held payload >-------
mem_rsp_read_data ----< read data valid >-----
```

- The CPU asserts `mem_req_valid` only when it has a request and the optional `MEMORY_WAIT_CYCLES` pre-issue delay has elapsed.
- While `mem_req_valid=1` and `mem_req_ready=0`, the CPU holds address, access kind, write enable and write data stable.
- The backend accepts exactly one transfer on an edge where both valid and ready are high.
- Read data must be valid at the acceptance edge. The CPU samples it on that edge for instruction fetches, LOAD/LOADR and RET.
- A write side effect must occur only on the acceptance edge, not merely because valid is asserted.
- If the CPU withdraws valid before ready (for example, because reset is asserted), the backend must abandon the unaccepted request and must not commit a side effect later.

## Reset and wait-state behavior

Reset is synchronous at the CPU. While reset is asserted, `mem_req_valid` is low, CPU-side ready is suppressed, PC and architectural state return to reset values, and memory contents are preserved. The external backend should treat a request withdrawn before its acceptance edge as aborted. It must not queue a delayed write and commit it after valid has gone low.

`MEMORY_WAIT_CYCLES` is retained as a deterministic test parameter. It delays presentation of the request to the backend; it is not a replacement for backend readiness. The CPU accepts a transaction only when the optional delay has elapsed and the backend asserts `mem_req_ready`. This composes with an independent backend wait-state source.

## Verification

`von_neumann/rtl/tb_von_neumann_cpu16_external_memory.v` implements an independent memory backend with its own wait counter. It checks held request metadata under back-pressure, data returned on accepted reads, exactly-once writes, LOAD after STORE, and CALL/RET stack traffic.

The test matrix covers:

- `RF_LAYOUT=0` and `RF_LAYOUT=2`;
- CPU pre-issue wait 0 and 2 cycles;
- backend wait 2 cycles;
- four accepted data transactions (STORE, LOAD, CALL, RET) and exactly two writes;
- instruction fetches and correct final register, memory and stack state.

The same CPU remains available with `USE_EXTERNAL_MEMORY=0`, which selects the internal inferred array and preserves the original testbench behavior.

## Current limits

This interface is an RTL request/response contract, not a complete physical memory subsystem. A target integration still needs a characterized SRAM/BRAM macro or controller, timing constraints, reset/abort handling, and implementation-specific read latency adaptation. The current interface is single-beat, one-outstanding, 8-bit word-addressed, 16-bit data, and synchronous at the acceptance edge. It does not yet implement burst transfers, byte enables, multiple outstanding IDs, cache/coherence, ECC or variable-latency response channels separated from request acceptance.