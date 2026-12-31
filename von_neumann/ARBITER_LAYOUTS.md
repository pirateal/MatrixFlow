# Shared-memory arbiter layouts

## Purpose

The CPU uses one physical memory port for instruction fetch and data access. The arbiter supports two operating contracts, selected at elaboration time. The choice is architectural configuration, not a runtime mode switch.

## General two-client mode

`EXCLUSIVE_REQUESTS=0` selects the round-robin arbiter.

- Fetch and data requests may be asserted together.
- Exactly one client is granted in a cycle.
- A lone requester is serviced immediately.
- When both are pending, priority alternates after each accepted transfer.
- The requester must hold `valid` and its payload until its `ready` is asserted.
- The round-robin preference changes only on `memory_valid && memory_ready`.

This is the safe default for a reusable arbiter whose clients are not guaranteed to be mutually exclusive.

## CPU-exclusive mode

`EXCLUSIVE_REQUESTS=1` removes round-robin priority logic. The upstream CPU controller guarantees that fetch and data requests cannot overlap: fetch is issued in fetch/prefetch states, while data access is issued during execution.

Two address implementations are available:

| `ADDRESS_LAYOUT` | Implementation | Expression |
|---|---|---|
| 0 | Conventional mux | `grant_data ? data_address : fetch_address` |
| 1 | Masked OR | `(fetch_address & {8{grant_fetch}}) | (data_address & {8{grant_data}})` |

The masked-OR implementation is equivalent when at most one grant is active. When neither request is active, the raw address bus is not architecturally meaningful; consumers must qualify it with `memory_valid`.

Do not select `ADDRESS_LAYOUT=1` in the general round-robin mode. The generate condition deliberately falls back to the conventional mux unless exclusive mode is enabled.

## Compile-time AUTO selection

The CPU bus controller resolves `FETCH_ADDRESS_LAYOUT=2` and `ARBITER_ADDRESS_LAYOUT=2` at elaboration:

| `PIPELINED_FETCH` | Effective fetch layout | Effective arbiter layout | Joint mapping area | ABC delay estimate |
|---:|---:|---:|---:|---:|
| 0 (baseline) | 0 (nested mux) | 1 (masked OR) | 251.902 | 271.63 ps |
| 1 (fetch fusion) | 1 (masked OR) | 0 (nested mux) | 289.674 | 349.76 ps |

The values above are from the repeat-checked 18-configuration Nangate45 sweep in [workflow run #396](https://github.com/pirateal/MatrixFlow/actions/runs/51700626482). The area and delay are synthesis/mapping estimates, not placed-and-routed results. AUTO now selects the measured joint Pareto candidate independently for each path.

This is a compile-time decision based on the measured topology sweep. It avoids adding a runtime selector to the datapath. Explicit layout values 0 and 1 remain available for controlled experiments.

## Verification

The RTL workflow checks both contracts:

- `tb_von_neumann_memory_arbiter.v`: contention, round-robin alternation, bounded waiting, back-pressure stability, and randomized shared-memory transactions.
- `tb_von_neumann_exclusive_arbiter_layouts.v`: 20,000 deterministic randomized cycles comparing mux and masked-OR implementations under the exclusive-request contract. It compares selected addresses only while `memory_valid` is asserted.
- The CPU controller workflow separately checks manual and AUTO layouts, fetch fusion, and back-pressure behavior.

Latest exclusive-layout equivalence validation: [GitHub Actions run #391](https://github.com/pirateal/MatrixFlow/actions/runs/51697999489). Both CPU-reference and RTL-simulation jobs passed.

## Design rule

Keep the general arbiter as the default reusable primitive. Use the exclusive fast path only where the upstream state machine proves mutual exclusion. Select the address topology at elaboration using measured results; do not assume masked OR is universally faster or smaller than a mux.
