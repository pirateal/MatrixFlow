# Full unified-memory CPU mapping results

**Latest report:** [GitHub Actions run #51745788449](https://github.com/pirateal/MatrixFlow/actions/runs/51745788449)
**Commit:** `35778e4a4c6c0f97a129b00dba8edcd494fb5a7b`
**Library:** pinned Nangate45 typical Liberty, Yosys/ABC technology mapping

The complete 256 × 16-bit unified-memory CPU was mapped across four physical register-file layouts and both fetch-fusion settings. Every configuration was mapped twice; area and constrained ABC delay matched exactly between the two repetitions. The independent audit [run #51748053904](https://github.com/pirateal/MatrixFlow/actions/runs/51748053904) reran the same eight configurations with Yosys 0.52; all sixteen area/timing pairs matched the main workflow exactly. Its `cpu-v1-ppa-audit` artifact includes the CSV and all 32 raw mapping logs. The report was generated and uploaded as the `full-cpu-mapping-report` artifact.

## Latest eight-configuration sweep

| RF layout | Fetch fusion | Mapped area | ABC delay (ps) | Pareto |
|---:|:---:|---:|---:|:---:|
| 0 — conventional word-major | off | 35728.056 | 997.46 | yes |
| 0 — conventional word-major | on | 35844.830 | 1117.32 |  |
| 1 — bit-plane variable-index | off | 35578.830 | 1256.86 |  |
| 1 — bit-plane variable-index | on | 35650.650 | 1060.60 | yes |
| 2 — bit-plane one-hot masked-OR | off | 35481.208 | 1075.25 | yes |
| 2 — bit-plane one-hot masked-OR | on | 35533.078 | 1205.37 |  |
| 3 — word-major one-hot masked-OR | off | 35446.096 | 1190.40 | yes |
| 3 — word-major one-hot masked-OR | on | 35502.488 | 1076.86 | yes |

## Pareto interpretation

Four configurations are non-dominated in the area/delay plane:

- **Lowest delay:** layout 0, fetch fusion off — area 35728.056, delay 997.46 ps.
- **Lowest area:** layout 3, fetch fusion off — area 35446.096, delay 1190.40 ps.
- **Balanced non-fused point:** layout 2, fetch fusion off — only 0.10% above the lowest-area configuration, with 115.15 ps lower estimated delay.
- **Balanced fused point:** layout 3, fetch fusion on — lowest area among fused configurations, with 16.26 ps higher estimated delay than the fastest fused configuration (layout 1).

This supports retaining the current compile-time AUTO policy as a Pareto compromise: layout 2 when fusion is off and layout 3 when fusion is on. It does **not** make those two AUTO outcomes the absolute fastest configurations. The conventional layout 0 remains the fastest measured non-fused configuration; layout 1 is the fastest measured fused configuration.

## Method and limits

The same RTL source set, pinned Nangate45 typical library, `INV_X1` input driver, 1.0 fF output load, and ABC `-D 1000` delay target were used across the sweep. The area extraction uses the same synthesis passes and Liberty library but no IO constraint file; the delay extraction uses the shared IO constraint file. Each area and timing result was repeated and checked for exact equality.

These are Yosys/ABC technology-mapping estimates. They are not placed-and-routed STA, FPGA LUT/register utilization, clock frequency, power, energy, or silicon measurements. The inferred 256 × 16-bit behavioral memory is mapped into standard-cell logic rather than a compiled SRAM macro, so top-level area is strongly influenced by the memory model.

Earlier runs #422 and #414 recorded prior mapping snapshots. Their numbers are historical and should not be mixed with this latest report; the latest exact-repeat dataset above is authoritative for commit `35778e4a4c6c0f97a129b00dba8edcd494fb5a7b`.