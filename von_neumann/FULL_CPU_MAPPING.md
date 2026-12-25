# Full unified-memory CPU mapping results

The complete 16-bit CPU was mapped with Yosys/ABC against the Nangate45 typical library. The design includes the 256x16 unified memory, memory arbiter, bus controller, execution unit, ALU layout 4, and each supported register-file layout.

The sweep covers four register-file layouts and both fetch-fusion settings. Every configuration was synthesized twice; area and constrained delay matched exactly between repeats.

| Register-file layout | Fused fetch | Cell area | ABC delay (ps) |
|---:|:---:|---:|---:|
| 0 — conventional word array | off | 35308.042 | 996.19 |
| 0 — conventional word array | on | 35503.020 | 997.33 |
| 1 — bit-plane variable-index mux | off | 35148.176 | 1149.05 |
| 1 — bit-plane variable-index mux | on | 35196.588 | 1298.99 |
| 2 — bit-plane one-hot masked OR | off | **35031.136** | 1050.44 |
| 2 — bit-plane one-hot masked OR | on | 35161.210 | 1086.98 |
| 3 — word-major one-hot masked OR | off | 35087.262 | 1062.77 |
| 3 — word-major one-hot masked OR | on | 35137.536 | **993.13** |

## Pareto result

Two points are non-dominated in this sweep:

- **Lowest delay:** register-file layout 3, fused fetch on — area 35137.536, delay 993.13 ps.
- **Lowest area:** register-file layout 2, fused fetch off — area 35031.136, delay 1050.44 ps.

Layout 3 with fused fetch is both smaller and faster than the previous layout-0 baseline (35308.042 area, 996.19 ps). Layout 2 without fusion remains the smallest configuration. The result shows that register-file organization and fetch policy interact: the best measured combination is not simply the best isolated register-file layout or the best isolated controller layout.

## Layout 3 structure

Layout 3 keeps conventional word-major storage but replaces variable-index read selection with one-hot decoded read masks and masked-OR reduction. The same decoded address is shared across the 16 data bits. Writes use a decoded word select. R0 remains hardwired to zero.

This is an alternative MatrixFlow-oriented organization to the bit-plane layouts: it explores whether a shared decode across the word width can preserve compact storage while avoiding a deep variable-index read mux.

## Interpretation and limits

The full-CPU result is specific to ALU layout 4 and this Nangate45 mapping flow. Delay is a constrained ABC synthesis/mapping estimate, not placed-and-routed STA. The fused-fetch cycle-level behavior must still be evaluated against workload instruction mix and memory wait states. Keep the configuration selectable rather than treating the mapping estimate as a universal performance guarantee.

## Reproduction

The workflow maps all eight configurations twice, rejects any non-identical repeat, parses separate area and constrained-timing logs, writes CSV and Markdown Pareto reports, and uploads the `full-cpu-mapping-report` artifact.

The eight-configuration mapping sweep passed again, with exact repeat equality, in [GitHub Actions run #422](https://github.com/pirateal/MatrixFlow/actions/runs/51708903022); the same run also passed the integrated layout-3 plus fused-fetch CPU differential test. The integrated test compares cycle-by-cycle against the baseline for the non-fused configurations, then compares the fused CPU's architectural state at halt because fetch fusion intentionally changes intermediate cycle timing. The earlier mapping sweep is recorded in [run #414](https://github.com/pirateal/MatrixFlow/actions/runs/51705369389).
