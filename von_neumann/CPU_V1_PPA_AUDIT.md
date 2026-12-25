# MatrixFlow CPU v1 — independent PPA audit

**Scope:** full 16-bit unified-memory CPU, RF_LAYOUT 0–3, fetch fusion off/on, ALU_LAYOUT=4.  
**Reference dataset:** [main CPU run #51745788449](https://github.com/pirateal/MatrixFlow/actions/runs/51745788449), code commit `35778e4a4c6c0f97a129b00dba8edcd494fb5a7b`.  
**Independent reproduction:** performed by the dedicated workflow in this branch; results are published as the `cpu-v1-ppa-audit` artifact.

## Reference full-CPU mapping dataset

The main CPU workflow ran all eight configurations and repeated each area and timing mapping twice. Exact repeat equality was required. The following table is the complete report from that run:

| RF layout | Fetch fusion | Mapped area | ABC delay (ps) |
|---:|:---:|---:|---:|
| 0 — conventional word-major | off | 35728.056 | 997.46 |
| 0 — conventional word-major | on | 35844.830 | 1117.32 |
| 1 — bit-plane variable-index | off | 35578.830 | 1256.86 |
| 1 — bit-plane variable-index | on | 35650.650 | 1060.60 |
| 2 — bit-plane one-hot masked-OR | off | 35481.208 | 1075.25 |
| 2 — bit-plane one-hot masked-OR | on | 35533.078 | 1205.37 |
| 3 — word-major one-hot masked-OR | off | 35446.096 | 1190.40 |
| 3 — word-major one-hot masked-OR | on | 35502.488 | 1076.86 |

## Pareto analysis

The globally non-dominated configurations in this dataset are:

- RF_LAYOUT=0, fusion off: fastest estimated delay (997.46 ps), with area 35728.056.
- RF_LAYOUT=1, fusion on: 1060.60 ps at area 35650.650.
- RF_LAYOUT=2, fusion off: 1075.25 ps at area 35481.208.
- RF_LAYOUT=3, fusion off: lowest mapped area (35446.096), with delay 1190.40 ps.

Comparisons should also be made within a fixed fetch policy:

- **Fusion off:** layout 3 is the smallest; layout 2 is only 35.112 area units (about 0.10%) larger but reduces the ABC delay estimate by 115.15 ps. Layout 0 is the fastest overall non-fused point.
- **Fusion on:** layout 3 is the smallest fused configuration (35502.488 area, 1076.86 ps); layout 1 is the fastest fused configuration (35650.650 area, 1060.60 ps).

The current compile-time AUTO policy (layout 2 without fusion, layout 3 with fusion) is a reasonable area/delay compromise. It is **not** the fastest configuration in either mode. Do not describe AUTO as an absolute speed winner.

## Independent audit implementation

The audit runner, `experiments/von_neumann/cpu_v1_signoff_audit.py`, independently reruns the eight configurations using the same RTL source set, pinned Nangate45 typical Liberty file, synthesis passes, INV_X1 input driver, 1.0 fF output load and ABC delay target. Each configuration runs twice. The parser rejects missing/extra configurations, missing/duplicate repeat IDs and any non-identical area or delay values. It computes a fresh Pareto frontier and emits CSV and Markdown summaries.

Dedicated PR validation workflow: `.github/workflows/matrixflow-cpu-v1-ppa-audit.yml`. The generated artifact includes all area/timing logs, CSV and Markdown report.

## Synthesis assumptions and limits

- Area runs omit the external IO constraint file; timing runs use `set_driving_cell INV_X1` and `set_load 1.0`.
- The full 256 × 16-bit behavioral memory is synthesized into standard-cell logic, not a compiled SRAM macro. It materially influences top-level area and timing.
- ABC delay is a pre-layout estimate with no placement, routing, extracted parasitics, clock-tree synthesis or sign-off STA.
- The report does not provide FPGA LUT/FF/BRAM fit, maximum clock frequency, dynamic/static power, energy, yield or measured silicon results.
- These figures are suitable for same-flow RTL architecture comparisons only. They must not be marketed as physical CPU PPA.

## Decision

Keep the four RF implementations selectable. Retain the current AUTO policy as an explicit Pareto compromise until a target-specific FPGA or physical-design flow demonstrates a stronger choice. A future physical memory macro and placement/routing pass may change the ranking substantially.