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
4. If the memory applies back-pressure, the controller advances `pc` to the successor address and enters the `STATE_PREFETCH` state. In that state, the fetch request uses the held PC, `instruction_valid` is suppressed, and the instruction register remains unchanged. The completed instruction therefore cannot execute again while the request waits.
5. When the fetch is accepted, the controller captures the successor instruction and returns to `STATE_EXECUTE`. The PC was already advanced when the prefetch state was entered; there is no separate `prefetch_pc` register or `prefetch_pending` flag.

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


## Memory-latency sensitivity sweep — run #270

The CPU now has an optional deterministic `MEMORY_WAIT_CYCLES` simulation parameter. Its default is **0**, which retains the prior immediate-ready memory behavior. When set above zero, the model delays acceptance of each shared-memory request by that many wait cycles. The same parameter is applied to the baseline controller and every fused configuration, so each comparison uses identical instruction-fetch and data-access latency.

The workload sweep was run with `MEMORY_WAIT_CYCLES=0`, `1` and `3`, covering the same ALU-heavy, branch-heavy and LOAD/STORE-heavy programs at each setting. GitHub Actions run [#270](https://github.com/pirateal/MatrixFlow/actions/runs/51593512066) passed on commit `b1314873ea57764e5b8ca20de97582490b16619a`. Both CPU-reference and RTL jobs passed, including the full 11-network ALU comparison, all 22 area mappings, all 22 constrained timing mappings, their 44 repeatability checks, the controller back-pressure test, baseline-vs-fused CPU equivalence and the three-workload sweep at each wait setting.

Measured cycle counts:

| Configured memory wait | Workload | Baseline cycles | Fused cycles | Cycles saved | Reduction |
|---:|---|---:|---:|---:|---:|
| 0 | ALU-heavy | 26 | 14 | 12 | 46.2% |
| 0 | Branch-heavy | 14 | 8 | 6 | 42.9% |
| 0 | LOAD/STORE-heavy | 22 | 20 | 2 | 9.1% |
| 1 | ALU-heavy | 39 | 27 | 12 | 30.8% |
| 1 | Branch-heavy | 21 | 15 | 6 | 28.6% |
| 1 | LOAD/STORE-heavy | 41 | 39 | 2 | 4.9% |
| 3 | ALU-heavy | 65 | 53 | 12 | 18.5% |
| 3 | Branch-heavy | 35 | 29 | 6 | 17.1% |
| 3 | LOAD/STORE-heavy | 79 | 77 | 2 | 2.5% |
| 0 | Mixed branch (one not-taken, one taken JZ) | 12 | 7 | 5 | 41.7% |
| 1 | Mixed branch (one not-taken, one taken JZ) | 18 | 13 | 5 | 27.8% |
| 3 | Mixed branch (one not-taken, one taken JZ) | 30 | 25 | 5 | 16.7% |

The absolute saving is stable across the three tested wait settings: 12 cycles for the ALU-heavy program, 6 for the taken-branch-heavy program, 2 for the memory-heavy program, and 5 for the mixed taken/not-taken branch program. The percentage benefit falls as memory wait time becomes a larger fraction of total runtime. In particular, the single-port machine must still serialize each LOAD/STORE with instruction fetch; fetch fusion does not create another memory port or overlap a data request with an instruction request.

Run #270's original three-workload log:

```text
PASS: fetch-fusion workload sweep memory_wait=0; compute 26->14, branch 14->8, memory 22->20 cycles
PASS: fetch-fusion workload sweep memory_wait=1; compute 39->27, branch 21->15, memory 41->39 cycles
PASS: fetch-fusion workload sweep memory_wait=3; compute 65->53, branch 35->29, memory 79->77 cycles
```

The mixed branch case was added and passed in run [#272](https://github.com/pirateal/MatrixFlow/actions/runs/51594402776). It first clears the zero flag with LDI and verifies a not-taken JZ, then executes XOR to set the zero flag and verifies a taken JZ that skips the next instruction. All five CPU configurations (baseline plus four fused variants) matched final registers, flags and all memory words at each configured wait setting. Exact results:

```text
PASS: fetch-fusion workload sweep memory_wait=0; compute 26->14, branch-taken 14->8, memory 22->20, branch-mixed 12->7 cycles
PASS: fetch-fusion workload sweep memory_wait=1; compute 39->27, branch-taken 21->15, memory 41->39, branch-mixed 18->13 cycles
PASS: fetch-fusion workload sweep memory_wait=3; compute 65->53, branch-taken 35->29, memory 79->77, branch-mixed 30->25 cycles
```

**Model limitation:** `MEMORY_WAIT_CYCLES` is a deterministic RTL ready/valid delay model, not a characterized SRAM/DRAM timing model. It applies the same configured delay to every accepted shared-memory transaction; it does not model burst behavior, refresh, banks, row hits, cache effects, variable contention, or physical interconnect. The measured results are cycle-count comparisons for these three short programs. They are not benchmark claims for a real processor or silicon speedups. The default remains `PIPELINED_FETCH=0` and `MEMORY_WAIT_CYCLES=0`; fetch fusion is an explicit selectable mode.


## Deterministic mixed-instruction differential program — run #275

A separate 40-instruction straight-line program was added to test instruction interactions beyond the short hand-written workloads. A fixed-seed xorshift generator builds seven initial LDI operations followed by eight groups of ALU, LDI, STORE and matching LOAD instructions, then HALT. The first four ALU instructions guarantee ADD, XOR, AND and OR; register operands and later ALU operation choices vary deterministically. Data operations use eight addresses in the shared data region.

The test runs one baseline CPU and four fused variants (native/MatrixFlow register files crossed with native/hybrid ALUs). Each fused configuration is compared against the baseline for final PC, all registers, zero flag and every one of the 256 memory words. The same generated program is run at all three memory wait settings.

GitHub Actions run [#275](https://github.com/pirateal/MatrixFlow/actions/runs/51594724640) passed both CPU-reference and RTL jobs. Results:

| Memory wait | Baseline cycles | Fused cycles | Cycles saved |
|---:|---:|---:|---:|
| 0 | 80 | 57 | 23 |
| 1 | 136 | 113 | 23 |
| 3 | 248 | 225 | 23 |

The program contains 23 non-memory instructions (seven initial LDI instructions, eight ALU operations and eight further LDI instructions). The fused controller removes exactly one separate fetch/execute boundary cycle for each of these instructions. The eight STORE/LOAD pairs still use the shared memory port, so they do not create additional overlap opportunities. The absolute savings therefore remains 23 cycles as memory wait increases, while the percentage reduction falls.

Exact RTL log:

```text
PASS: deterministic 40-instruction mixed program; memory_wait=0 baseline=80 fused=57 cycles
PASS: deterministic 40-instruction mixed program; memory_wait=1 baseline=136 fused=113 cycles
PASS: deterministic 40-instruction mixed program; memory_wait=3 baseline=248 fused=225 cycles
```

This is deterministic generated-program differential testing, not exhaustive verification over all 16-bit instruction streams. The program intentionally has no branches; taken and not-taken branch handling is covered separately by the branch-heavy and mixed-branch directed programs.


## Register-indirect memory operations — run #286

The CPU ISA includes **LOADR** (opcode A) and **STORER** (opcode B). LOADR obtains its effective address from the low byte of the register selected by `ra`; STORER uses register-file read port A for source data in `rd` and read port B for the base in `ra`. Both use the same shared-memory ready/valid request channel.

The expanded test exercises three base-register cases: R1, R7 (highest register) and hardwired-zero R0. It stores and reloads three distinct values through R1 and R7, then stores to address zero through R0 after the original instruction at word zero has already been fetched, and loads that word back. The baseline and four fused CPU variants must match for final PC, halt, every register, zero flag and all 256 memory words.

GitHub Actions run [#286](https://github.com/pirateal/MatrixFlow/actions/runs/51596204799) passed the full CPU-reference and RTL workflow:

| Memory wait | Baseline cycles | Fused cycles | Cycles saved |
|---:|---:|---:|---:|
| 0 | 34 | 26 | 8 |
| 1 | 59 | 51 | 8 |
| 3 | 109 | 101 | 8 |

Exact RTL log:

```text
PASS: LOADR/STORER indirect addressing; memory_wait=0 baseline=34 fused=26 cycles
PASS: LOADR/STORER indirect addressing; memory_wait=1 baseline=59 fused=51 cycles
PASS: LOADR/STORER indirect addressing; memory_wait=3 baseline=109 fused=101 cycles
```

The eight-cycle saving corresponds to the eight register-only LDI instructions. The eight LOADR/STORER requests still use the only memory port, so their latency is not overlapped with instruction fetch.

## Self-modifying unified-memory program — run #290

The CPU now has a directed self-modifying-code test. The program constructs the instruction words `0x1000` (LDI R0,0) and `0xF000` (HALT) using its own ADD operations, writes them through STORER over two instruction words that have already executed, and then jumps back to execute the updated code. This checks that a later instruction fetch observes a prior data write to the same unified memory.

GitHub Actions run [#290](https://github.com/pirateal/MatrixFlow/actions/runs/51596866275) passed with the baseline controller and all four fused variants:

| Memory wait | Baseline cycles | Fused cycles | Cycles saved |
|---:|---:|---:|---:|
| 0 | 42 | 24 | 18 |
| 1 | 65 | 47 | 18 |
| 3 | 111 | 93 | 18 |

All five CPU versions checked the final PC, halt state, registers, zero flag, modified instruction words and every word in the 256-word memory. The same values were observed at all three wait settings.

Exact RTL log:

```text
PASS: unified-memory self-modifying code; memory_wait=0 baseline=42 fused=24 cycles
PASS: unified-memory self-modifying code; memory_wait=1 baseline=65 fused=47 cycles
PASS: unified-memory self-modifying code; memory_wait=3 baseline=111 fused=93 cycles
```

The fixed 18-cycle difference corresponds to the 18 register-only instructions in the program whose successor fetch is overlapped. The two STORER operations continue to occupy the shared port. This is a functional single-port stored-program test; it does not include an instruction cache or cache-coherence behavior.

## Nangate45 controller/arbiter mapping — run #295

The fetch-fusion controller and shared-memory arbiter were also mapped as one isolated block against the pinned Nangate45 typical Liberty library, with the same Yosys/ABC flow, `INV_X1` primary-input drive, 1.0 fF output load and no wire-load model. The workflow maps both modes twice and requires the repeated area and delay values to match.

Run [#295](https://github.com/pirateal/MatrixFlow/actions/runs/51597435219), using the PC-reuse implementation, reported:

| Controller mode | Nangate45 mapped area | ABC estimated delay |
|---|---:|---:|
| Baseline (`PIPELINED_FETCH=0`) | 288.344 | 479.74 ps |
| Fetch fusion (`PIPELINED_FETCH=1`) | 312.018 | 546.09 ps |
| Difference | +23.674 (+8.21%) | +66.35 ps (+13.83%) |

Both measurements repeated exactly within the same run. This is substantially smaller area overhead than the first implementation, which stored a second 8-bit prefetch address instead of reusing the PC. That earlier run (#287) measured a same-run increase from 291.536 to 401.128 area units (+37.6%) and from 398.63 to 549.50 ps (+37.8%).

The two runs used the same pinned library and flow but different RTL revisions and produced somewhat different baseline estimates, so the relevant comparisons are each run's own baseline-versus-fused pair. Do not compare absolute baseline numbers across the two runs as though they were obtained from one invocation.

The mapped block contains the bus controller and arbiter, not the memory macro, complete CPU, register file or execution unit. The delay is a pre-layout ABC estimate; it does not include placement, routing, extracted parasitics or a signoff clock constraint. The current design has demonstrated cycle savings but still carries an 8.2% controller/arbiter area premium and 13.8% estimated delay premium in this isolated mapping. The next experiment is to simplify arbitration in the CPU-specific case where fetch and data requests are mutually exclusive by construction, while preserving the general round-robin arbiter for independent clients.


## CPU-specific exclusive-request arbiter — run #321

The CPU controller now instantiates the memory arbiter with `EXCLUSIVE_REQUESTS=1`. In this mode, the arbiter directly grants the fetch or data request instead of using its round-robin priority state and grant logic. The general arbiter parameter defaults to `EXCLUSIVE_REQUESTS=0`, so independent two-client users retain the original round-robin behavior.

This optimization is valid only because the CPU controller guarantees mutually exclusive channels: FETCH requests only instruction data; ordinary LOAD/STORE requests occur in EXECUTE while fused successor-fetch is disabled; a fused successor fetch is only requested when `data_valid=0`; and a pending fetch suppresses the data client. HALTED produces no requests. New assertions check this invariant cycle-by-cycle in the controller stall test, generated 40-instruction program, indirect LOADR/STORER program, nested CALL/RET program and stack underflow/overflow tests.

GitHub Actions run [#321](https://github.com/pirateal/MatrixFlow/actions/runs/51600338588) completed successfully, with both CPU-reference and RTL jobs passing. The pinned Nangate45 mapping step compared the CPU-specific exclusive-request controller/arbiter in fusion-off and fusion-on modes and repeated both mappings exactly:

| Mode | Mapped area | ABC delay |
|---|---:|---:|
| Exclusive arbiter, fusion off | 289.940 | 355.88 ps |
| Exclusive arbiter, fusion on | 301.378 | 405.93 ps |
| Fusion increment | +11.438 (+3.94%) | +50.05 ps (+14.06%) |

The change from the previous PC-reuse controller mapping (run #295) reduces the same-run fusion area premium from 8.21% to 3.94%. The pre-layout delay premium is not reduced: the two runs report approximately 13.8% and 14.1% respectively. Since these measurements come from separate RTL/workflow revisions, compare each run's internal baseline/fused pair rather than comparing absolute baseline values across runs.

This maps only the controller and arbiter logic, not the full CPU or memory macro. It is a Yosys/ABC standard-cell mapping estimate with the pinned Nangate45 library and the common IO constraint model; no placement, route, parasitic extraction, signoff STA or power analysis is included. The general round-robin arbiter remains the default parameterized implementation; the exclusive mode is selected only inside the CPU controller and is protected by the mutual-exclusion assertions.

## Pending-fetch FSM-state encoding — experiment in progress

The separate pending-prefetch flag has now been removed from the CPU controller candidate. The existing 2-bit state register had one unused encoding, so the stalled successor-fetch condition is represented as `STATE_PREFETCH=2'd3`. The PC still holds the outstanding target address, and `instruction_valid` is asserted only in `STATE_EXECUTE`. A completed instruction therefore cannot be executed again while the successor fetch is pending.

This revision is intended to remove a separate state flip-flop and simplify the pending-fetch control. It remains an experiment until the complete CPU, back-pressure, branch, indirect-memory and stack tests pass and the same pinned-library area/timing mapping is extracted. Fewer RTL registers alone do not establish lower mapped area or faster timing.


## Pending-fetch FSM-state encoding — run #330

The separate `prefetch_pending` register has been replaced by the controller's previously unused fourth state encoding, `STATE_PREFETCH=2'd3`. The outstanding successor address remains in the PC register. `instruction_valid` is now simply asserted in `STATE_EXECUTE`; during `STATE_PREFETCH`, the completed instruction is already retired and cannot be presented to the execution unit again.

GitHub Actions run [#330](https://github.com/pirateal/MatrixFlow/actions/runs/51602242896) passed both the CPU-reference and full RTL-simulation jobs. Coverage included CALL/RET nested stack operation, stack underflow/overflow, the production ALUs, 11 carry-network alternatives, generic and Nangate45 synthesis, controller fetch/data back-pressure, the mixed instruction workloads, deterministic 40-instruction program, indirect LOADR/STORER and the complete unified-memory CPU integration. The controller stall test still confirms the target PC, request address and held instruction remain stable while the successor-fetch request is waiting.

The pinned Nangate45 mapping, with the CPU-specific exclusive arbiter, repeated exactly:

| Controller mode | Mapped area | ABC estimated delay |
|---|---:|---:|
| Fusion off | 277.704 | 304.02 ps |
| Fusion on | 291.270 | 367.19 ps |
| Fusion increment | +13.566 (+4.89%) | +63.17 ps (+20.78%) |

Compared with the earlier PC-reuse controller using the same exclusive-arbiter option in run #321 (289.940 / 301.378 area units and 355.88 / 405.93 ps), the FSM-state implementation reduced mapped area in both modes and reduced absolute estimated delay in both modes. Within the new run, fusion-on still carries a 4.89% area premium and 20.78% delay premium. These are separate-run comparisons of two revisions, not a single-run A/B remap of both RTL implementations.

The end-to-end cycle-count results remain unchanged. Run #330 passed the following benchmark output:

```text
PASS: fetch-fusion workload sweep memory_wait=0; compute 26->14, branch-taken 14->8, memory 22->20, branch-mixed 12->7 cycles
PASS: deterministic 40-instruction mixed program; memory_wait=0 baseline=80 fused=57 cycles
PASS: LOADR/STORER indirect addressing; memory_wait=0 baseline=34 fused=26 cycles
PASS: fetch-fusion workload sweep memory_wait=1; compute 39->27, branch-taken 21->15, memory 41->39, branch-mixed 18->13 cycles
PASS: deterministic 40-instruction mixed program; memory_wait=1 baseline=136 fused=113 cycles
PASS: LOADR/STORER indirect addressing; memory_wait=1 baseline=59 fused=51 cycles
PASS: fetch-fusion workload sweep memory_wait=3; compute 65->53, branch-taken 35->29, memory 79->77, branch-mixed 30->25 cycles
PASS: deterministic 40-instruction mixed program; memory_wait=3 baseline=248 fused=225 cycles
PASS: LOADR/STORER indirect addressing; memory_wait=3 baseline=109 fused=101 cycles
```

Nested CALL/RET also passed at 0/1/3 configured wait cycles (20→16, 35→31, and 65→61 cycles respectively). Underflow and overflow guards passed at all three wait settings with stack pointer and memory bounds preserved.

**Interpretation:** the unused FSM state was a useful place to encode pending fetch. It removed a separate state bit and produced a smaller/faster mapped controller than the earlier PC-reuse implementation. Fetch fusion remains optional, and the current controller/arbiter mapping still exhibits a larger estimated delay than fusion-off. No physical timing or silicon speed claim is made.

## Next controller timing experiment: successor-address selection

The remaining mapped delay premium is being investigated in the address-selection path. The current controller selects among the held PC, branch target and incremented PC, and the shared-port arbiter then selects between the fetch and data addresses. A separate one-hot/masked address-selection layout will be compared against the existing nested mux layout under the same exclusive-request arbiter, memory-ready model, Nangate45 library and IO constraints. It will remain optional until it passes the branch/back-pressure and full-CPU tests and shows a repeatable improvement.


## Fetch-address selection layouts and execute-done gating — runs #341, #347 and #348

The fetch-address selector is now parameterized as `FETCH_ADDRESS_LAYOUT`:

- Layout 0: nested mux selection between the held PC, branch target and incremented PC.
- Layout 1: one-hot masked-OR selection of those same three sources.

Both layouts passed the dedicated two-cycle branch-target fetch-stall test and the full CPU differential test. The MatrixFlow register-file/hybrid-ALU variant used the one-hot fetch selector; the other fused variants retained the nested selector.

With the CPU-specific exclusive arbiter and the completion-gated request path, the repeated Nangate45 mappings from run [#348](https://github.com/pirateal/MatrixFlow/actions/runs/51609195250) were:

| Fetch selector | Fusion | Area | ABC delay |
|---|---:|---:|---:|
| Nested mux (0) | Off | 277.704 | 304.02 ps |
| Nested mux (0) | On | 289.674 | 366.68 ps |
| One-hot masked OR (1) | Off | 275.842 | 302.42 ps |
| One-hot masked OR (1) | On | 289.674 | 365.79 ps |

All four configurations were mapped twice with exact repeats. With fusion enabled, the one-hot selector has the same mapped area and improves estimated delay by only 0.89 ps (about 0.24%). With fusion disabled, it is 0.67% smaller and 0.53% faster. This is a small result, not a major architectural win. The nested-mux implementation therefore remains the default; one-hot remains an independently selectable option for further combinations.

Run #348 passed the complete CPU-reference and RTL-simulation jobs. In addition to the earlier CPU suite, its expanded CI step compiled and executed the 40-instruction random differential program, register-indirect LOADR/STORER test and unified-memory self-modifying-code test at 0, 1 and 3 memory-wait cycles. It also ran the controller test for both fetch-address selectors and checked the held target during a stalled fetch.

A separate **no-`execute_done`-gate experiment** was also evaluated in run [#347](https://github.com/pirateal/MatrixFlow/actions/runs/51609051094). The fused-fetch request was asserted from `STATE_EXECUTE && !data_valid && !execute_halt`, relying on the current execution unit's property that all non-memory operations complete in the same execute cycle. The full CPU functional suite passed, including random, indirect, self-modifying, branch, stack and wait-state tests. However, the repeated mapping was worse:

| Fetch selector | Fusion | Area | ABC delay |
|---|---:|---:|---:|
| Nested mux (0) | Off | 277.704 | 304.02 ps |
| Nested mux (0) | On, no execute-done gate | 282.492 | 463.44 ps |
| One-hot masked OR (1) | Off | 275.842 | 302.42 ps |
| One-hot masked OR (1) | On, no execute-done gate | 288.876 | 376.72 ps |

Removing the gate saves some mapped area, but increases the estimated delay substantially (nested: 366.68 to 463.44 ps; one-hot: 365.79 to 376.72 ps). The active controller has therefore restored `execute_done` gating. The early-fetch variant is not promoted.

The default CPU parameter remains `FETCH_ADDRESS_LAYOUT=0`. Both fetch-address layouts remain available for controlled comparison. The current validated CPU controller also retains the execute-completion gate so a future multi-cycle non-memory instruction cannot launch a successor fetch before it has completed.


## Independent fetch-address and arbiter-address selection matrix — run #360

The shared-port arbiter now exposes an optional `ADDRESS_LAYOUT=1` mode. It replaces the final fetch/data address mux with a masked-OR selection, but only when `EXCLUSIVE_REQUESTS=1`; the general round-robin arbiter retains its priority mux. The integrated CPU exposes this as `ARBITER_ADDRESS_LAYOUT`.

Together with the existing `FETCH_ADDRESS_LAYOUT`, this creates two independently selectable address stages. The controller-level benchmark maps both layouts × fusion off/on, repeats every combination twice, and checks both request types under memory back-pressure.

GitHub Actions run [#360](https://github.com/pirateal/MatrixFlow/actions/runs/51610000032) passed the full RTL and CPU-reference jobs. All eight controller mappings repeated exactly, all four controller back-pressure combinations passed, and the full CPU suite passed, including nested CALL/RET, stack underflow/overflow, mixed branch workloads, the random 40-instruction program, indirect memory, self-modifying unified memory and all three configured memory-wait settings.

Measured results:

| Fetch address layout | Arbiter address layout | Fusion | Mapped area | ABC delay |
|---|---|---:|---:|---:|
| Nested mux (0) | Priority mux (0) | Off | 277.704 | 304.02 ps |
| Nested mux (0) | Priority mux (0) | On | **282.758** | **359.37 ps** |
| Nested mux (0) | Masked OR (1) | Off | **251.902** | **271.63 ps** |
| Nested mux (0) | Masked OR (1) | On | 291.270 | 368.82 ps |
| One-hot (1) | Priority mux (0) | Off | 275.842 | 302.42 ps |
| One-hot (1) | Priority mux (0) | On | 290.206 | 413.76 ps |
| One-hot (1) | Masked OR (1) | Off | 271.320 | **265.63 ps** |
| One-hot (1) | Masked OR (1) | On | 294.196 | 470.31 ps |

For the fusion-off controller, the masked-OR arbiter is an interesting optimization: with nested fetch selection, area falls from 277.704 to 251.902 (−9.29%) and estimated delay from 304.02 to 271.63 ps (−10.65%). Combining both one-hot stages gives the lowest fusion-off delay (265.63 ps) and still smaller area than the nested/nested reference.

For fusion-on, the result reverses. The nested/nested implementation is the smallest and fastest of the four (282.758 area units, 359.37 ps). Changing only the arbiter to masked OR increases area to 291.270 and delay to 368.82 ps. Enabling both one-hot stages increases the estimates further to 294.196 and 470.31 ps. Therefore the masked-OR arbiter is not promoted as the default for the fused CPU.

The active CPU defaults remain `FETCH_ADDRESS_LAYOUT=0` and `ARBITER_ADDRESS_LAYOUT=0`. Both alternatives remain available for synthesis experiments. The general round-robin arbiter is unchanged and still uses the ordinary mux.

These are isolated controller/arbiter Nangate45 mappings with the pinned library and common IO constraints, not a routed full-CPU PPA result. No placement, routing, extracted parasitics, signoff STA or power numbers are included. The exact same-run repeated values support the internal ranking, but the small controller testbench results should not be generalized directly to silicon.

## Negative result: removing execute-completion gating — run #347

The controller was also tested without `execute_done` in the fused successor-fetch request. The full functional suite passed, but the mapped delay became substantially worse. With nested fetch selection, the fusion-on controller measured 282.492 area units and 463.44 ps versus the completion-gated result of 282.758 and 359.37 ps in the newer matrix. The one-hot fetch configuration without completion gating measured 288.876 and 376.72 ps.

The no-gate candidate saves only a small amount of area and loses significant timing. The completion-gated implementation has been restored; `execute_done` remains in the request condition so a future multi-cycle non-memory instruction cannot issue a successor fetch before retirement.


## Compile-time AUTO address-selection policy — initial validation, run #365

The CPU and controller parameters now accept three values for each address selector:

- `0`: nested mux;
- `1`: one-hot masked OR;
- `2`: AUTO, resolved at elaboration from `PIPELINED_FETCH`.

The intended AUTO policy is one-hot fetch and arbiter address selection when fusion is disabled, and nested muxes when fusion is enabled. It is a compile-time choice, not a run-time switching circuit. The integrated CPU defaults to AUTO while retaining explicit 0/1 overrides.

GitHub Actions run [#365](https://github.com/pirateal/MatrixFlow/actions/runs/51611055639) passed both CPU-reference and RTL-simulation jobs, including the entire full-CPU suite. Its 18-configuration mapping matrix repeated all measurements exactly. For fusion-off AUTO, the measured result matched the explicit one-hot/one-hot mapping (271.320 area units, 265.63 ps).

The fusion-on AUTO mapping in #365 measured 292.334 area units / 329.62 ps, which did **not** match the explicit nested/nested result (282.758 / 359.37 ps). This unexpected difference was not yet explained. The #365 mapping script redundantly applied a separate `chparam` to the arbiter module even though the controller instance already overrides the arbiter parameters. A follow-up mapping removes that redundant module-level override. A dedicated elaboration test also checks the resolved AUTO localparams and explicit override behavior. Do not treat the fusion-on AUTO PPA choice as settled until these follow-up checks pass and its synthesis result is understood.


## AUTO layout resolution confirmed — runs #366 and #367

The first AUTO sweep (#365) showed an unexpected fusion-on mapping when the Yosys script separately applied `chparam` to the arbiter module and also instantiated that arbiter from the controller with an effective parameter override. The controller's instance already supplies both `EXCLUSIVE_REQUESTS` and the effective address layout, so the additional root-level arbiter override was redundant. It has been removed from the mapping flow.

Run [#366](https://github.com/pirateal/MatrixFlow/actions/runs/51612261675) reran all 18 manual/AUTO combinations, each twice, using only the controller's instance parameterization. Both CPU-reference and RTL jobs passed. The corrected AUTO results now match the corresponding explicit modes exactly within the same run:

| AUTO mode | Equivalent explicit setting | Area | ABC delay |
|---|---|---:|---:|
| Fusion off: AUTO/AUTO | One-hot/one-hot (1/1) | 272.650 | 277.98 ps |
| Fusion on: AUTO/AUTO | Nested/nested (0/0) | 289.940 | 364.63 ps |

The same run's nested/nested fusion-off baseline was 277.704 area units / 304.50 ps. Thus, under this particular mapping run, AUTO fusion-off selected the smaller/faster one-hot implementation; fusion-on selected the nested implementation and reproduced its explicit result. The exact numbers are specific to run #366 and must not be mixed with the separate run #360 values.

Run [#367](https://github.com/pirateal/MatrixFlow/actions/runs/51612384587) also passed the direct elaboration assertion:

```text
PASS: AUTO fetch layouts resolve one-hot/one-hot without fusion and nested/nested with fusion; explicit overrides preserved
```

This bench inspects the resolved controller localparams for both fusion settings and two explicit override cases. Both CPU-reference and full RTL-simulation jobs passed. The default CPU now uses the compile-time AUTO policy; designers can still select either layout manually by setting parameter values 0 or 1.

The AUTO choice changes only elaboration-time logic selection; it does not add a run-time mode mux, register, or controller state. The general round-robin arbiter remains unchanged because the CPU's exclusive-request option is a separate compile-time parameter.


## Full unified-memory CPU Nangate45 mapping — conventional register file, run #371

The first complete CPU mapping now includes the execution unit, hybrid 4×4 ALU (`ALU_LAYOUT=4`), conventional 8×16 register file and the behavioral 256×16 unified memory. The memory is mapped into standard-cell logic by Yosys; it is **not** a compiled SRAM macro, so the result is useful as a same-flow RTL comparison but should not be interpreted as a realistic memory-macro area estimate.

GitHub Actions run [#371](https://github.com/pirateal/MatrixFlow/actions/runs/51613396806) passed both jobs. The full CPU was mapped with `PIPELINED_FETCH=0` and `PIPELINED_FETCH=1`, AUTO address layouts, and the same pinned Nangate45 library / `INV_X1` / 1.0 fF / no-wire-load IO model. Both area and timing mappings were repeated twice with exact equality:

| Full CPU configuration | Mapped area | ABC estimated delay |
|---|---:|---:|
| Conventional RF, hybrid ALU, fusion off | 35,275.590 | 1,017.42 ps |
| Conventional RF, hybrid ALU, fusion on | 35,333.046 | 1,024.06 ps |
| Fusion increment | +57.456 (+0.163%) | +6.64 ps (+0.653%) |

The full-CPU delta is much smaller than the controller-only delta because the mapped hierarchy includes 4,096 bits of behavioral unified memory plus its address/read/write logic. That memory representation dominates the overall mapped area and affects the reported critical combinational delay. The full-CPU result is therefore the more relevant top-level estimate for this RTL configuration, while the isolated controller map remains useful for identifying local control-path trade-offs.

This mapping still uses a flop/mux implementation of the behavioral memory, not a target SRAM macro. It also remains pre-layout ABC timing: no placement, routing, parasitic extraction, clock-tree synthesis, signoff STA or power measurement. It should not be presented as a physical frequency or silicon PPA result. Run #372 extends this comparison to the MatrixFlow bit-plane register-file layout.


## Full CPU mapping with both register-file architectures — run #372

The full unified-memory CPU mapping was extended to cover both register-file layouts, each with fetch fusion disabled/enabled, using the same hybrid ALU and AUTO address policy. The behavioral 256×16 memory is mapped to standard-cell logic in this experiment; it is not a memory macro.

GitHub Actions run [#372](https://github.com/pirateal/MatrixFlow/actions/runs/51614148870) passed both CPU-reference and full RTL-simulation jobs. All four full-CPU area/timing configurations were repeated twice with exact equality:

| Register file | Fusion | Full CPU area | ABC estimated delay |
|---|---:|---:|---:|
| Conventional words (`RF_LAYOUT=0`) | Off | 35,275.590 | 1,017.42 ps |
| Conventional words (`RF_LAYOUT=0`) | On | 35,333.046 | 1,024.06 ps |
| MatrixFlow bit planes (`RF_LAYOUT=1`) | Off | 35,164.136 | 1,074.31 ps |
| MatrixFlow bit planes (`RF_LAYOUT=1`) | On | 35,230.370 | 1,191.24 ps |

Fetch-fusion overhead in the full CPU:

| Register file | Area increase | Delay increase |
|---|---:|---:|
| Conventional | +57.456 (+0.163%) | +6.64 ps (+0.653%) |
| MatrixFlow bit planes | +66.234 (+0.188%) | +116.93 ps (+10.88%) |

Comparing the register-file architectures directly, the bit-plane implementation is slightly smaller in this full mapping: 111.454 area units (0.316%) smaller with fusion off, and 102.676 (0.291%) smaller with fusion on. Its estimated delay is higher by 56.89 ps (5.59%) and 167.18 ps (16.33%) respectively. These are full CPU A/B comparisons with all other RTL and parameters held constant, so the bit-plane storage/read implementation is a clear next timing target. The mapped full CPU includes the large behavioral unified-memory array, so the register-file area differences are diluted by the memory and its address/read/write logic.

**Engineering conclusion:** retain the MatrixFlow bit-plane register file as a valid alternative, but do not infer that it is automatically faster because its storage is transposed into bit planes. The current implementation uses variable-index selection from each bit plane for the two read ports. The next experiment should compare that mux-style selection with an explicit shared one-hot register-address decoder and masked-OR read network, and measure the register file both in isolation and inside the full CPU.

The full CPU delay values are pre-layout ABC estimates after mapping the behavioral memory to standard cells. They are not SRAM-macro PPA, placed/routed timing, signoff STA, clock frequency or power measurements.


## MatrixFlow one-hot bit-plane register file — RF_LAYOUT=2, run #384

A third 8×16 register-file implementation has been added without replacing the earlier variants:

- `RF_LAYOUT=0`: conventional word-major 8×16 register file.
- `RF_LAYOUT=1`: original MatrixFlow bit-plane storage with variable-index read selection.
- `RF_LAYOUT=2`: MatrixFlow bit-plane storage with one-hot decoded register addresses and masked-OR reads.

The new layout decodes each of the two read addresses to one of seven one-hot bits, masks each 7-entry bit plane and OR-reduces the selected bit. The write address is also decoded once and shared across all sixteen bit planes; each plane uses a single synchronous vector-update process. R0 decodes to all zeroes, preserving its hardwired-zero semantics. The original RF_LAYOUT=1 remains available as a reference.

GitHub Actions run [#384](https://github.com/pirateal/MatrixFlow/actions/runs/51616754431) passed both CPU-reference and full RTL-simulation jobs. The three register-file versions were compared after directed walking-one/walking-zero traffic, attempted writes to R0 and 3,000 deterministic random writes. Both read ports were checked across all 64 address pairs after each write, and the complete 128-bit debug-register view was compared:

```text
PASS: conventional, mux bit-plane and one-hot bit-plane 8x16 register files equivalent; directed patterns and 3000 randomized writes verified
```

The 11-configuration CPU instruction test also passed, adding the RF_LAYOUT=2/hybrid-ALU core to ADD, XOR, AND, OR, LOAD, STORE, branch and HALT checks. The random 40-instruction CPU and indirect LOADR/STORER test both exercised the new fused RF_LAYOUT=2/hybrid-ALU CPU at 0, 1 and 3 memory-wait cycles, comparing registers, flags, PC and all 256 memory words against the baseline.

### Isolated register-file Nangate45 mapping

All three RF layouts were mapped twice with the pinned Nangate45 library and the same input-drive/output-load constraints. Repeated area and delay figures matched exactly:

| Register-file layout | Mapped area | ABC estimated delay |
|---|---:|---:|
| Conventional word-major (0) | 1,278.662 | 321.64 ps |
| MatrixFlow bit planes, variable-index read (1) | 1,156.036 | 313.64 ps |
| MatrixFlow bit planes, one-hot masked-OR read (2) | **996.702** | 315.72 ps |

RF_LAYOUT=2 reduces the isolated mapped area by **13.78%** versus RF_LAYOUT=1 and **22.05%** versus conventional. Its delay is 2.08 ps (0.66%) above RF_LAYOUT=1, but 5.92 ps (1.84%) below conventional. This is a strong area reduction with effectively similar delay to the earlier bit-plane layout.

### Full 256×16 CPU mapping

The complete CPU was also mapped with the hybrid ALU, AUTO controller address policy, all three register-file layouts, and fusion off/on. The 256×16 behavioral unified memory is expanded to standard-cell logic by the synthesis flow; it is not a compiled SRAM macro. All four repeated mappings for each RF/fusion configuration matched exactly:

| Register file | Fusion | Full CPU area | ABC estimated delay |
|---|---:|---:|---:|
| Conventional (0) | Off | 35,275.590 | 1,017.42 ps |
| Conventional (0) | On | 35,333.046 | 1,024.06 ps |
| Variable-index bit planes (1) | Off | 35,132.748 | 1,115.34 ps |
| Variable-index bit planes (1) | On | 35,171.318 | 1,127.72 ps |
| One-hot bit planes (2) | Off | **35,143.388** | **1,003.40 ps** |
| One-hot bit planes (2) | On | **35,180.096** | 1,138.38 ps |

With fusion disabled, RF_LAYOUT=2 is **10.64% faster** by the ABC estimate than RF_LAYOUT=1 (1,003.40 versus 1,115.34 ps), while the complete CPU area is only 0.03% larger. It is also 1.38% faster and 0.37% smaller than the conventional CPU in this mapping.

With fusion enabled, RF_LAYOUT=2 is 10.66 ps (0.95%) slower than RF_LAYOUT=1 and 114.32 ps (11.16%) slower than conventional, although still 0.43% smaller in area than conventional. This interaction suggests that the critical path depends on the combination of RF read selection and fused successor-fetch control; the isolated RF delay alone does not predict the full CPU timing for every mode.

**Current decision:** keep RF_LAYOUT=2 as a verified, selectable MatrixFlow alternative. It is particularly promising for the non-fused CPU, where it is both smaller and faster than RF_LAYOUT=1 in the current full-CPU mapping. Do not globally replace RF_LAYOUT=1 or claim that the new RF is always faster: fusion-on results are mixed and need a timing-path diagnosis. The full CPU’s behavioral-memory mapping and ABC delay remain pre-layout estimates, not physical SRAM, routed timing, signoff STA, frequency or power results.
