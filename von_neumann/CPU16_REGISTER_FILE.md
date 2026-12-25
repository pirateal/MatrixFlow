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
| Fused fetch off | 2 — bit-plane one-hot | Near-minimum area (0.057% above layout 3 off), with 72.66 ps lower estimated delay |
| Fused fetch on | 3 — word-major one-hot | Lowest mapped area among fused configurations; 105.87 ps slower than the fastest fused layout (layout 0) |

The latest full-CPU sweep with the selectable backend ports is [run #51750638044](https://github.com/pirateal/MatrixFlow/actions/runs/51750638044); its repeated-mapping table is in [FULL_CPU_MAPPING.md](FULL_CPU_MAPPING.md). The Pareto results show that no single physical layout is fastest and smallest in every mode: layout 0 off is the fastest non-fused configuration, layout 3 off is the smallest non-fused configuration, layout 0 on is the fastest fused configuration, and layout 3 on is the smallest fused configuration. The AUTO choices are deliberate Pareto compromises, not universal speed winners.

Explicit layouts 0–3 remain available and override AUTO. A dedicated integrated test compares AUTO against the corresponding explicit layout in both fetch modes.

The integrated AUTO-policy test and the full CPU RTL suite passed in [GitHub Actions run #428](https://github.com/pirateal/MatrixFlow/actions/runs/51710066499).

## Verification

The register-file testbench instantiates all four layouts with identical inputs. It checks every pair of read addresses after reset, walking-one and walking-zero patterns for each writable register, ignored writes to R0, and 3,000 deterministic randomized writes. After each write it checks all 64 combinations of the two read ports and compares the complete debug-register vector.

The integrated CPU test additionally executes arithmetic, LOAD/STORE and branch instructions using each register-file organization. The fused-fetch configuration is compared at architectural completion rather than cycle-by-cycle because fetch fusion intentionally changes instruction timing.

## Full-CPU mapping result

The latest full-CPU Nangate45 sweep is [run #51745788449](https://github.com/pirateal/MatrixFlow/actions/runs/51745788449). Its eight configurations were each repeated twice with exact area and timing equality. The independent PPA audit [run #51748053904](https://github.com/pirateal/MatrixFlow/actions/runs/51748053904) reproduced every area and delay value exactly with Yosys 0.52.

The globally non-dominated configurations are:

- Layout 0, fusion off: fastest estimated delay, 997.46 ps (area 35728.056).
- Layout 1, fusion on: 1060.60 ps (area 35650.650).
- Layout 2, fusion off: 1075.25 ps (area 35481.208).
- Layout 3, fusion off: lowest mapped area, 1190.40 ps (area 35446.096).

Within fusion-on choices, layout 3 is the lowest-area configuration (35502.488 area, 1076.86 ps) and layout 1 is the fastest (35650.650 area, 1060.60 ps). The full table and flow assumptions are in [FULL_CPU_MAPPING.md](FULL_CPU_MAPPING.md) and [CPU_V1_PPA_AUDIT.md](CPU_V1_PPA_AUDIT.md).

These are pre-layout Yosys/ABC mapping estimates, not placed-and-routed timing, FPGA fit or power results.

## Interpretation

The current AUTO policy remains an explicit Pareto compromise: layout 2 without fusion keeps area close to the minimum while improving estimated delay; layout 3 with fusion gives the smallest fused area, but is not the fastest fused configuration. Keep all four layouts selectable until a target-specific physical implementation confirms the trade-off.
