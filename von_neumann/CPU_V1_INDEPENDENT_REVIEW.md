# MatrixFlow CPU v1 — independent architecture and hazard review

**Review branch:** `mf-cpu-v1-independent-review-v1`  
**Reviewed source head:** `84f87b6caf199ec3468b02b906328fb710b746ef`  
**Latest complete RTL/synthesis evidence for the reset-corrected CPU RTL:** [run #51745788449](https://github.com/pirateal/MatrixFlow/actions/runs/51745788449), code commit `35778e4a4c6c0f97a129b00dba8edcd494fb5a7b`  
**Scope:** the synchronous 16-bit CPU, unified-memory path, ISA, controller, arbiter, execution unit, reset/fault behavior, synthesis assumptions and current tests. Review-only; no RTL or testbench changes were made on this branch.

## Executive conclusion

No remaining architectural correctness blocker was identified in the documented synchronous CPU subset during this source review. The code-level reset defect found during the independent audit has been corrected and its accepted-edge STORE/CALL regressions passed in the complete 51-step workflow. The Python architectural model also matched the RTL in 21 retirement-state configurations.

The CPU should nevertheless remain a **v1 functional RTL candidate**, not be described as a completed physical CPU or a clockless MatrixFlow implementation. Two integration risks require explicit control before a real memory backend or future controller extensions are added: the current top-level memory-ready path is a simulation delay model rather than a connected physical-memory ready interface, and the CPU's exclusive-request arbiter mode depends on a controller mutual-exclusion invariant.

## Findings

### Major — physical memory readiness is not connected through the CPU top

**Evidence:** `von_neumann/rtl/von_neumann_cpu16.v` declares `memory_ram_ready` but the controller receives the locally generated `memory_ready` signal from the deterministic `MEMORY_WAIT_CYCLES` model. The shared-memory instance's `.ready(memory_ram_ready)` output is not fed back into the request-ready path. `von_neumann/rtl/von_neumann_shared_memory256x16.v` currently implements `ready = valid` and asynchronous reads.

**Impact:** this is correct for the current functional inferred-array model and its deterministic test delay. It is not yet a general physical-memory interface. Replacing the array with an SRAM controller, FPGA BRAM wrapper or variable-latency memory will require a real memory `ready` response to be combined with the optional test delay and returned to the arbiter/controller. The request commit must also remain qualified by reset.

**Recommendation:** define one explicit backend handshake boundary: request valid/address/access-kind/write data into the memory subsystem, actual memory-ready/read data back out, and a single accepted-transfer event. Keep the current deterministic delay model as a test wrapper around that boundary rather than as a replacement for backend readiness.

### Major — exclusive arbiter mode relies on upstream mutual exclusion

**Evidence:** `von_neumann/rtl/von_neumann_memory_arbiter.v` lines 39–44 set `grant_fetch = fetch_valid` and `grant_data = data_valid` in `EXCLUSIVE_REQUESTS` mode. The output logic at lines 62–80 combines those grants and can assert both ready outputs if both requests are asserted. It is therefore deliberately not a two-request arbiter in this mode.

**Current protection:** `von_neumann/rtl/von_neumann_cpu_bus_controller.v` only raises the data client while executing a data instruction; normal fetch is in FETCH/PREFETCH; fused successor fetch is gated by `execute_done && !data_valid`. This makes the current CPU state machine mutually exclusive. The controller, fetch-fusion and stack regressions also contain mutual-exclusion checks for exercised sequences.

**Impact:** no simultaneous grant was observed in the reviewed paths or the passing full regression. The hazard is future-change sensitivity: adding a new request source or altering fetch fusion can violate an assumption that the exclusive arbiter does not enforce locally.

**Recommendation:** add a dedicated invariant assertion at the controller/arbiter boundary (`!(fetch_valid && data_valid)` whenever exclusive mode is selected), run it across every CPU configuration and generated program, and retain the general round-robin arbiter mode for independent two-client users. If simultaneous requests are ever allowed, do not select `EXCLUSIVE_REQUESTS=1`.

### Minor — architectural differential is broad but not exhaustive

**Evidence:** `von_neumann/reference/cpu16.py` is an instruction-level architectural model, and `experiments/von_neumann/cpu16_reference_diff.py` generates post-instruction expected traces. The RTL differential bench checks PC, halt, all registers, Z, stack pointer, fault flags and all 256 memory words. The runner exercises 21 combinations (RF layouts and wait settings plus stack/illegal fault cases).

**Assessment:** this is a valuable independent oracle, not merely a comparison between alternative RTL implementations. It intentionally does not model cycle timing, back-pressure phases, fetch fusion or external bus behavior. Those are covered by separate RTL tests, but the full product of opcode encodings × RF/ALU layouts × fusion × memory latency × reset phase is not exhaustively enumerated.

**Recommendation:** keep the Python model as the architectural oracle. Extend generated differential programs over time to cover all canonical opcodes, boundary operand values, ignored/reserved fields, stack depths and reset-recovery points. Keep cycle-level protocol properties in dedicated RTL assertions rather than conflating them with the instruction-level model.

### Minor — scope and physical evidence

- `von_neumann/CPU16_ISA.md` and `von_neumann/UNIFIED_CPU16.md` now document the 8-bit word address, 16-bit data/instruction width, single Z flag, canonical encodings, bounded memory stack and synchronous reset behavior.
- The stack shares the unified 256-word code/data memory. Software must reserve its configured stack range; it is not a separate stack RAM.
- The CPU remains synchronous, single issue and single memory port. Fetch fusion does not overlap data/stack requests with instruction fetch.
- The current Yosys/ABC Nangate45 numbers are pre-layout technology-mapping estimates. The 256 × 16-bit behavioral memory is expanded into standard-cell logic; no SRAM macro, placement/routing, sign-off STA, FPGA fit, power or energy measurement is included.
- Interrupts, privilege modes, general exceptions, byte enables, memory-mapped I/O, caches, multiply/divide and full NZCV flags remain outside the documented v1 ISA.

These limits are not defects in the stated v1 simulation scope. They become release blockers only if the project claims a physical FPGA/ASIC CPU, a characterized external memory subsystem, clockless execution or capabilities outside the frozen ISA.

The full-CPU PPA dataset has since been independently reproduced in [audit run #51748053904](https://github.com/pirateal/MatrixFlow/actions/runs/51748053904) using Yosys 0.52 and the pinned Nangate45 typical library. All eight RF/fetch configurations were repeated twice with exact area/timing equality; the measurements match the main CPU run #51745788449 exactly. This strengthens confidence in the repeatability of the synthesis screen, but does not change the pre-layout limitations above.

## External memory handshake follow-up — prototype validated

The CPU follow-up branch `mf-cpu-v1-memory-backend-v1` has implemented the real memory-ready path as an opt-in external backend, while retaining the internal inferred array as the default (`USE_EXTERNAL_MEMORY=0`). The top-level interface exposes request valid/access kind/write enable/address/write data and backend ready/read data.

**Functional evidence:** [full CPU run #51750638044](https://github.com/pirateal/MatrixFlow/actions/runs/51750638044) passed 55/55 RTL/synthesis steps and 11/11 Python reference steps. The external-backend workload exercised instruction fetch, STORE, LOAD, CALL and RET with backend wait=2; it checked stable request metadata under back-pressure and exactly-once writes across RF_LAYOUT 0/2 and CPU wait 0/2.

**Reset-abort evidence:** [run #51751101372](https://github.com/pirateal/MatrixFlow/actions/runs/51751101372) passed all four RF_LAYOUT 0/2 × CPU wait 0/2 combinations with backend wait=4. A valid but unaccepted external STORE was withdrawn by reset, memory remained unchanged, and only the restarted retry committed.

**Synthesis evidence:** [run #51751389690](https://github.com/pirateal/MatrixFlow/actions/runs/51751389690) passed Yosys `synth`, `check -assert` and `stat` for both internal and external memory modes (7/7 workflow steps).

The original review's physical-memory-ready finding is therefore addressed at the RTL interface and functional-test level. The remaining limitation is target integration: no characterized SRAM/BRAM macro, target-specific timing/latency adapter, FPGA fit or physical implementation is included. The external-backend changes were merged with the latest CPU docs into candidate commit `b92f565640056cf1beead3879fd05f85bad70773`. Exact-head validation all passed: [full CPU/RTL #51752430962](https://github.com/pirateal/MatrixFlow/actions/runs/51752430962) completed 55/55 RTL/synthesis and 11/11 Python steps; [reset-abort #51752430825](https://github.com/pirateal/MatrixFlow/actions/runs/51752430825) passed all four configurations; [Yosys internal/external synthesis #51752430728](https://github.com/pirateal/MatrixFlow/actions/runs/51752430728) passed both modes (7/7 steps). Physical SRAM/BRAM macro integration and target-specific FPGA validation remain open.

## Reset hazard found and corrected

A dedicated reset-edge test reproduced a real side-effect hazard: when reset was asserted on the same rising edge that an otherwise-ready STORE was accepted, CPU state reset but the shared-memory write still committed. The failing evidence was [workflow #51745693488](https://github.com/pirateal/MatrixFlow/actions/runs/51745693488), which reported `memory[80]=002a` instead of the sentinel `abcd`.

Commit `35778e4a4c6c0f97a129b00dba8edcd494fb5a7b` corrected the memory commit boundary in `von_neumann/rtl/von_neumann_cpu16.v` by qualifying the internal memory valid with `!reset`. The subsequent [full run #51745788449](https://github.com/pirateal/MatrixFlow/actions/runs/51745788449) passed the STORE/CALL reset-edge cases at waits 0, 1 and 3, plus all existing RTL, Python and mapping steps (51 RTL/synthesis steps total).

Additional reset and handshake coverage has since passed in [full run #51749066293](https://github.com/pirateal/MatrixFlow/actions/runs/51749066293), commit `22c218cafd1c897b46bfdc8b95d0eb20a12f5b84` (54/54 RTL/synthesis steps plus 11/11 Python reference steps):

- `tb_von_neumann_cpu16_reset_recovery.v`: reset during stalled STORE; reset after illegal-instruction and stack-underflow faults; fault clear and restart.
- `tb_von_neumann_cpu16_request_contract.v`: stable data-request payload and exactly-once transfer/write counts.
- `tb_von_neumann_cpu16_reset_bus_phase.v`: reset during stalled FETCH, fused PREFETCH, CALL and RET at wait=3.

All directed reset/handshake benches passed, in addition to the STORE/CALL accepted-edge reset-abort matrix at waits 0/1/3. This closes the directed RTL sensitivity portion of the reset audit; broader formal property checking and physical-memory integration remain separate tasks.

A follow-up branch `mf-cpu-v1-memory-backend-v1` now implements an optional external ready/valid memory interface, retaining internal inferred memory as the default. Its first validations exposed and corrected a hierarchy-compatibility issue, Verilog timescale typo and an incorrect LOAD test encoding. The current exact-head run is still validating the corrected external-backend matrix; do not yet treat that physical-backend path as passed.

## V1 release gates

1. **Resolve/accept the two major integration risks:** connect a real memory-ready backend before replacing the inferred array; enforce the exclusive-request invariant with an assertion at the module boundary.
2. **Complete the new reset/handshake run:** require all reset-recovery and request-contract cases to pass on the latest branch head.
3. **Complete the remaining independent reset review:** reset during FETCH/PREFETCH and stack transaction back-pressure, plus stability/exactly-once checks for each accepted data operation.
4. **Keep the PPA claims bounded:** the current eight-case RF/fetch sweep and 22-case ALU topology/selector repeatability data are useful synthesis screens, not physical sign-off.
5. **Freeze ISA and integrate serially:** merge only after issues #8–#11 have been reviewed and the complete CPU workflow passes on the final candidate commit.

## Source map

| Area | Primary source | Key evidence |
|---|---|---|
| Integrated CPU and reset gate | `von_neumann/rtl/von_neumann_cpu16.v` | memory wait-state model and reset-qualified memory commit near lines 37–105 |
| Fetch/execute sequencing | `von_neumann/rtl/von_neumann_cpu_bus_controller.v` | FETCH/EXECUTE/PREFETCH/HALTED FSM, fused fetch request and ready gating, lines 35–151 |
| General/exclusive arbitration | `von_neumann/rtl/von_neumann_memory_arbiter.v` | exclusive grants and general round-robin mode, lines 39–80 |
| ISA execution and faults | `von_neumann/rtl/von_neumann_cpu16_execution_unit.v` | opcode decode, stack bounds, execute/branch/data handshakes, sticky faults, lines 24–142 |
| Functional memory | `von_neumann/rtl/von_neumann_shared_memory256x16.v` | inferred array, asynchronous read, synchronous write, ready=valid |
| Independent architectural model | `von_neumann/reference/cpu16.py` | instruction-level ISA and architectural state |
| RTL differential harness | `experiments/von_neumann/cpu16_reference_diff.py` and `von_neumann/rtl/tb_von_neumann_cpu16_reference_diff.v` | 21 reference/RTL configurations |
| Reset edge regression | `von_neumann/rtl/tb_von_neumann_cpu16_reset_abort.v` | accepted-edge STORE/CALL reset behavior |
| Reset recovery / request protocol | `von_neumann/rtl/tb_von_neumann_cpu16_reset_recovery.v`, `tb_von_neumann_cpu16_request_contract.v` | new tests awaiting exact-head run |
| Latest CPU mapping | `von_neumann/FULL_CPU_MAPPING.md` | eight RF/fusion mappings, exact repeated results and Pareto trade-offs |

**Review disposition:** no blocker found for the tested synchronous functional subset after the reset-edge write fix. Keep the PR draft; the real-memory handshake integration and exclusive-request invariant need explicit treatment before physical-backend integration or a broader hardware release.