# Full unified-memory CPU mapping results

The complete 16-bit CPU was mapped with Yosys/ABC against the Nangate45 typical library. The design includes the 256x16 unified memory, memory arbiter, bus controller, execution unit, ALU layout 4, and each supported register-file layout.

The sweep covers three register-file layouts and both fetch-fusion settings. Every configuration was synthesized twice; area and constrained delay matched exactly between repeats.

| Register-file layout | Fused fetch | Cell area | ABC delay (ps) |
|---:|:---:|---:|---:|
| 0 | off | 35308.042 | 996.19 |
| 0 | on | 35503.020 | 997.33 |
| 1 | off | 35158.816 | 1124.23 |
| 1 | on | 35206.696 | 1151.35 |
| 2 | off | 35031.136 | 1050.44 |
| 2 | on | 35161.210 | 1086.98 |

## Pareto result

Two points are non-dominated in this sweep:

- **Lowest delay:** register-file layout 0, fused fetch off — area 35308.042, delay 996.19 ps.
- **Lowest area:** register-file layout 2, fused fetch off — area 35031.136, delay 1050.44 ps.

Layout 1 is dominated by layout 2 in this particular complete-CPU mapping: layout 2 is both smaller and faster. Fused fetch increases area in all three register-file configurations and does not improve the mapped delay in this workload.

This does not invalidate the fused-fetch cycle-level performance benefit demonstrated by the functional workload tests. The Nangate45 delay estimate is a synthesis/mapping metric for this specific integrated design, not a complete execution-time benchmark or placed-and-routed timing result. Keep fusion selectable and evaluate it against the target workload and memory latency.

## Reproduction

The workflow runs the six configurations twice and rejects any non-identical repeat. It then parses the separate area and constrained-timing logs, writes CSV and Markdown Pareto reports, and uploads the `full-cpu-mapping-report` artifact.

Validated by [GitHub Actions run #407](https://github.com/pirateal/MatrixFlow/actions/runs/51704644444).
