# 16-bit CPU register-file layout experiment

## Interface and semantics

The register file contains eight 16-bit architectural registers, two asynchronous read ports and one synchronous write port. R0 always reads as zero and writes to R0 are ignored. Synchronous reset clears all writable state. All four physical layouts implement identical architectural behaviour.

## Physical representations

All layouts store the same 112 writable state bits (R1-R7). The experiment changes physical organization and read/write selection, not the logical register contents.

| Layout | Representation | Read selection |
|---:|---|---|
| 0 | Conventional word-major array, eight 16-bit words | Variable-index word mux |
| 1 | Sixteen bit planes, each seven bits wide | Variable-index selection within each plane |
| 2 | Sixteen bit planes, each seven bits wide | Decode each read address once, mask each plane and reduce with OR |
| 3 | Conventional word-major array, eight 16-bit words | Decode each read address once, mask each word and reduce with OR |

Layout 1 is a transposition of the logical state: plane b stores bit b of R1-R7. Layout 2 keeps that bit-plane representation but replaces variable-index selection with shared one-hot decode and masked-OR reduction. Layout 3 retains word-major storage while applying one-hot decode across the eight words; each decoded word select is shared across all sixteen data bits.

The one-hot forms are not assumed to be smaller or faster in every context. Their purpose is to expose alternative Boolean structures to synthesis and measure the interaction with the rest of the CPU.

## AUTO selection

The integrated CPU accepts `RF_LAYOUT=4` as a compile-time AUTO policy:

| Fetch policy | Effective RF layout | Latest measured trade-off |
|---|---:|---|
| Fused fetch off | 2 — bit-plane one-hot | Near-minimum area (0.10% above layout 3 off), with 115 ps lower estimated delay |
| Fused fetch on | 3 — word-major one-hot | Lowest mapped area among fused configurations; 16 ps slower than the fastest fused layout (layout 1) |

The latest full-CPU sweep is [run #51745788449](https://github.com/pirateal/MatrixFlow/actions/runs/51745788449); its complete repeated-mapping table is in [FULL_CPU_MAPPING.md](FULL_CPU_MAPPING.md). The Pareto results show that no single physical layout is fastest and smallest in every mode: layout 0 off is the fastest overall non-fused configuration, layout 3 off is the smallest overall, layout 1 on is the fastest fused configuration, and layout 3 on is the smallest fused configuration. The AUTO choices are deliberate Pareto compromises, not universal speed winners.

Explicit layouts 0–3 remain available and override AUTO. A dedicated integrated test compares AUTO against the corresponding explicit layout in both fetch modes.

The integrated AUTO-policy test and the full CPU RTL suite passed in [GitHub Actions run #428](https://github.com/pirateal/MatrixFlow/actions/runs/51710066499).

## Verification

The register-file testbench instantiates all four layouts with identical inputs. It checks every pair of read addresses after reset, walking-one and walking-zero patterns for each writable register, ignored writes to R0, and 3,000 deterministic randomized writes. After each write it checks all 64 combinations of the two read ports and compares the complete debug-register vector.

The integrated CPU test additionally executes arithmetic, LOAD/STORE and branch instructions using each register-file organization. The fused-fetch configuration is compared at architectural completion rather than cycle-by-cycle because fetch fusion intentionally changes instruction timing.

## Full-CPU mapping result

The four layouts were measured in the complete 256x16 unified-memory CPU with ALU layout 4. The joint sweep found two Pareto candidates:

- Layout 2 with fused fetch off: lowest mapped area, 35031.136 Nangate45 area units at 1050.44 ps.
- Layout 3 with fused fetch on: lowest mapped delay, 35137.536 area units at 993.13 ps.

These are Yosys/ABC Nangate45 mapping estimates, not placed-and-routed timing or power results. See [FULL_CPU_MAPPING.md](FULL_CPU_MAPPING.md) for the complete eight-configuration table, repeatability checks and reproduction details.

## Interpretation

The best register-file organization depends on the fetch policy and the objective. Layout 2 is the measured area choice in the baseline CPU; layout 3 is the measured delay choice when paired with fused fetch. Keep these as selectable structures until a target-specific physical implementation confirms the same trade-off.
