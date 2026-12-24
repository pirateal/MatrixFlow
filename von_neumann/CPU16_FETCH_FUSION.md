# MatrixFlow 16-bit CPU: single-port execute/fetch fusion

## Goal

The unified von Neumann CPU uses one physical memory port for instruction fetches and data accesses. In the default controller, an ordinary ALU instruction uses one cycle to fetch the instruction and another to execute it. During that execute cycle, the shared memory port is otherwise idle because no data request is active.

The optional `PIPELINED_FETCH=1` mode uses that idle port to fetch the next instruction while the current non-memory instruction executes. It does not add a second memory port, dual-issue execution, or a clockless datapath. LOAD and STORE continue to use the shared port as data transactions; the following instruction is fetched after the data access is accepted.

The default remains `PIPELINED_FETCH=0`, preserving the original controller behavior. The parameter is exposed on `von_neumann_cpu16` and passed into `von_neumann_cpu_bus_controller`.

## Control behavior

For a completed non-memory instruction:

1. The controller calculates the successor address: the branch target when the branch is taken, otherwise `PC + 1`.
2. It requests that address from the instruction side of the existing arbiter during the current execute cycle.
3. If the memory accepts the request, the controller captures the successor instruction and advances the PC on the same clock edge that retires the current instruction. The state remains EXECUTE, so there is no separate FETCH cycle.
4. If the memory applies back-pressure, the controller records the successor address in `prefetch_pc`, sets `prefetch_pending`, and suppresses `instruction_valid`. The pending fetch address remains stable, and the completed instruction is not executed again while the request waits.
5. When the fetch is accepted, the controller captures the new instruction, updates the PC, clears `prefetch_pending`, and resumes instruction execution.

HALT has priority over successor fetch. A data-memory instruction does not issue a fetch at the same time: the data request is accepted first, then the controller returns to FETCH for its successor. This preserves the single-port memory contract.

## Verification

GitHub Actions run [#262](https://github.com/pirateal/MatrixFlow/actions/runs/51591611664) passed on commit `6c3ddb2a6f7886dc73bb7430b347f8d55e2bff58`. Both the CPU-reference and RTL-simulation jobs passed, including all earlier ALU, memory, bus, arbitration, register-file and unified-CPU checks.

Two new RTL testbenches cover the feature:

- `tb_von_neumann_cpu_bus_controller_fetch_fusion.v` selects `PIPELINED_FETCH=1`. It tests a single-port program with STORE, LOAD, a taken branch and HALT. It applies a two-cycle data-request wait and an additional two-cycle wait to the branch-target fetch. It checks the fetch address and PC remain stable during the pending successor request, and verifies `instruction_valid` is suppressed while the completed instruction is waiting for its successor fetch. The log reports:

  ```text
  PASS: fused fetch controller overlaps branch-target fetch, holds stalled prefetch once, and preserves STORE/LOAD on one shared port in 13 cycles
  ```

- `tb_von_neumann_cpu16_fetch_fusion.v` runs the full 14-instruction program on the original controller and four fused CPU configurations:
  - conventional register file + native ALU;
  - MatrixFlow bit-plane register file + native ALU;
  - conventional register file + hybrid ALU (`ALU_LAYOUT=4`);
  - MatrixFlow bit-plane register file + hybrid ALU.

  All versions exercise ADD, XOR, AND, OR, LOAD, STORE, a taken zero-flag branch, a skipped instruction and HALT. The test compares the final architectural state and stored-memory results against the baseline, and compares fused configurations cycle-by-cycle. The full CPU log reports:

  ```text
  PASS: single-port execute/fetch fusion preserves CPU state; baseline=26 cycles fused=18 cycles
  ```

For this test program, fetch fusion saves **8 cycles**, or **30.8%** of the baseline 26-cycle execution. The memory model in this end-to-end benchmark is the existing zero-wait shared-memory model (`ready = valid`). The controller-level test separately validates both data and instruction-fetch back-pressure. The 13-cycle controller result includes the deliberate fetch stall and is not a like-for-like speed comparison against the earlier 12-cycle non-fused controller test, which did not include that extra fetch stall.

## Generic synthesis overhead

Run #262 also synthesizes the unified-memory CPU with the hybrid ALU and both register-file layouts, with and without fetch fusion. Yosys 0.52 `proc; flatten; opt; memory; stat` reported:

| Register file | ALU | Fetch fusion | Generic cells | Wire bits |
|---|---|---:|---:|---:|
| Conventional | Hybrid 4×4 (`ALU_LAYOUT=4`) | Off | 1,686 | 23,946 |
| Conventional | Hybrid 4×4 (`ALU_LAYOUT=4`) | On | 1,706 | 24,024 |
| MatrixFlow bit-plane | Hybrid 4×4 (`ALU_LAYOUT=4`) | Off | 1,700 | 23,456 |
| MatrixFlow bit-plane | Hybrid 4×4 (`ALU_LAYOUT=4`) | On | 1,720 | 23,534 |

In this generic pre-technology-mapping view, the fetch-fusion controller adds 20 cells and 78 wire bits for either register-file layout (about 1.2% more generic cells). These are generic synthesis statistics, not standard-cell area, placed area, timing, power or physical implementation results.

## Current status and limits

- Fetch fusion is selectable, not the default. `PIPELINED_FETCH` defaults to 0.
- The current speed result is an instruction-count/cycle-count comparison for one test program using a zero-wait memory model. It is not a measured increase in clock frequency or silicon performance.
- The back-pressure test verifies the controller holds the prefetched target stable and does not assert `instruction_valid` again for the already-retired instruction while the successor fetch is stalled.
- Data accesses still serialize with instruction fetches because the architecture has one physical memory port.
- The CPU remains synchronous and clocked. No clockless behavior is claimed.
- A physical timing comparison would still need a defined target library, complete timing constraints, placement/routing, extracted interconnect parasitics and signoff STA.

The next useful benchmark is to vary instruction mix and memory wait states, measuring cycles per instruction for the baseline and fused modes with identical programs and memory behavior.


## Instruction-mix workload sweep — run #266

GitHub Actions run [#266](https://github.com/pirateal/MatrixFlow/actions/runs/51592514059) completed successfully on commit `3f94faa52ef78f7d65d7fca9db477d18cc6dc0f9`. The workload sweep ran three separate programs against the baseline controller and four fused variants (conventional/MatrixFlow register files crossed with native/hybrid ALUs). Every variant had to match the baseline's final PC, halt state, registers, zero flag and all 256 words of memory. All three cases passed.

| Instruction mix | Baseline cycles | Fused cycles | Cycles saved | Reduction |
|---|---:|---:|---:|---:|
| ALU-heavy | 26 | 14 | 12 | 46.2% |
| Branch-heavy | 14 | 8 | 6 | 42.9% |
| Memory-heavy | 22 | 20 | 2 | 9.1% |

The ALU-heavy program is mostly register-only arithmetic/logic, so successor fetch can be overlapped with most execute cycles. The branch-heavy program contains taken JZ/JMP operations; the fused controller fetches the branch target directly in the branch execute cycle. The memory-heavy program performs four LOADs and four STOREs. Each data operation still occupies the shared memory port, so the following instruction fetch must remain a separate cycle. This is why the measured saving is smaller for the memory-heavy case.

The CI log reports:

```text
PASS: workload=1 baseline=14 fused=8 cycles saved=6
PASS: workload=2 baseline=22 fused=20 cycles saved=2
PASS: workload=0 baseline=26 fused=14 cycles saved=12
PASS: fetch-fusion workload sweep complete; compute 26->14, branch 14->8, memory 22->20 cycles
```

These are cycle counts for three defined short programs with the CPU's current zero-wait internal shared-memory model. They should not be generalized into a universal CPI or speedup claim. The separate controller back-pressure test remains the evidence that a stalled successor fetch is held stable and the completed instruction is not re-executed; that test also retains a two-cycle data-memory wait. A future throughput study should repeat longer loops and sweep realistic instruction/data memory wait states with identical delays for baseline and fused modes.
