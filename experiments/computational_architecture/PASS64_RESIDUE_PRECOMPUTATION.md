# Pass64 — Per-Tile Coefficient-Residue Precomputation

## Objective

Pass64 tests whether the per-tile residue

    r(a,b,c,d) = (3a + 5b + 7c + 11d) mod 15

should be computed arithmetically inside every recurrence step or precomputed into a byte array and loaded by tile index.

The 120-byte Pass47 coefficient table remains unchanged. The residue selects one of its 15 rows, and the directional GF(16) coefficient still comes from the same table. Pass64 therefore tests only the source of the residue index, not the coefficient algebra or S-box.

The residue array contains one byte per tile: side^4 bytes. Its maximum tested size is 331,776 bytes at side 24.

## Correctness and CI

- The computed and precomputed paths use the same pointer-based row-major kernel and are compared byte-for-byte against the preferred Pass47/ANF result.
- Side-2 additionally compares the decoded output against the independent scalar byte oracle.
- Linux/GCC and Windows/MSVC compile, smoke exactness and all six benchmark sizes passed in [interleaved Pass64 workflow run #2](https://github.com/pirateal/MatrixFlow/actions/runs/51712735559).
- All 12 timing rows report exact_match=true and identical output checksums between the two variants.

The first repaired benchmark run measured all computed-residue repeats first and all precomputed-residue repeats second. That order could bias timings through thermal or frequency changes. The accepted run warms both paths and alternates the measurement order on every repeat.

## Method

Each benchmark executes four recurrence iterations and 15 timed repeats, reporting median milliseconds. The six lattice sides are 8, 12, 16, 20, 22 and 24.

The computed path calculates the residue expression inside each tile update. The precomputed path indexes the residue byte array. The residue array is constructed before the timed interval and reused across all recurrence iterations.

This is a deliberate steady-state kernel comparison: it measures the benefit once a lattice has an established topology and its per-tile coordinate residues can be reused. It does **not** include the one-time cost of building the residue array. For workloads that create a lattice and execute only one short recurrence, the setup cost must be included before deciding whether precomputation is beneficial.

Speedup is computed-kernel median divided by precomputed-kernel median. Values above 1 favour precomputation.

## Linux/GCC results

| Tiles/axis | Residue table | Computed kernel | Precomputed kernel | Speedup |
|---:|---:|---:|---:|---:|
| 8 | 4 KiB | 0.683589 ms | 0.674565 ms | 1.0134× |
| 12 | 20.25 KiB | 3.382973 ms | 3.346859 ms | 1.0108× |
| 16 | 64 KiB | 10.841884 ms | 10.836726 ms | 1.0005× |
| 20 | 156.25 KiB | 26.425735 ms | 26.728457 ms | 0.9887× |
| 22 | 228.77 KiB | 39.708257 ms | 38.892942 ms | 1.0210× |
| 24 | 324 KiB | 60.151393 ms | 59.841813 ms | 1.0052× |
| **Geometric mean** | — | — | — | **1.0065×** |

The precomputed residue path is about **0.65% faster** geometrically. It wins at five of six sizes, but is 1.13% slower at side 20. This is a small improvement and close enough to ordinary hosted-runner variation that it should be retested on the target CPU.

## Windows/MSVC results

| Tiles/axis | Residue table | Computed kernel | Precomputed kernel | Speedup |
|---:|---:|---:|---:|---:|
| 8 | 4 KiB | 0.804200 ms | 0.815200 ms | 0.9865× |
| 12 | 20.25 KiB | 4.475900 ms | 4.107000 ms | 1.0898× |
| 16 | 64 KiB | 13.093700 ms | 12.839300 ms | 1.0198× |
| 20 | 156.25 KiB | 31.874100 ms | 31.191900 ms | 1.0219× |
| 22 | 228.77 KiB | 46.560600 ms | 45.411500 ms | 1.0253× |
| 24 | 324 KiB | 68.845500 ms | 67.343200 ms | 1.0223× |
| **Geometric mean** | — | — | — | **1.0272×** |

The precomputed path is about **2.72% faster** geometrically, winning at five of six sizes. The smallest side regresses by 1.35%, while the larger sides show gains around 2.0–2.5%. Side 12 has a larger 8.98% gain and should be confirmed on the target CPU before creating a side-specific policy.

## Interpretation

1. Precomputation removes the modulo/residue arithmetic from the per-tile recurrence and replaces it with a byte lookup.
2. The effect is compiler-dependent: GCC's gain is small, while MSVC has a clearer positive average in this run.
3. The residue table grows as side^4 bytes, remaining below 0.325 MiB at the largest tested side. It is a separate read-only array in addition to the 120-byte coefficient table.
4. Because setup is outside the timed interval, the observed speedup is a steady-state kernel result. A one-shot workload must account for residue-table construction and any additional allocation.
5. These are hosted-runner timings, not target i5-10400 measurements.

## Decision

**Retain per-tile residue precomputation as an optional steady-state candidate; do not change the production path yet.** The GCC improvement is small, and the MSVC gain, though more convincing, still requires local confirmation. The serial Pass47/ANF reference and optional Pass51 worker path remain unchanged.

The next useful comparison is an amortisation sweep that adds residue-table construction time and varies the number of recurrence steps. That will identify the break-even iteration count for each lattice size rather than extrapolating from kernel-only timing.

## Reproduction

Run the Pass64 workflow [here](https://github.com/pirateal/MatrixFlow/actions/runs/51712735559). It compiles with GCC and MSVC, checks the scalar oracle at side 2, then benchmarks computed and precomputed residues at six lattice sizes with interleaved 15-repeat medians.


## Independent parallel replication — Research Factory

A second six-runner replication was executed as part of the [MatrixFlow Research Factory run](https://github.com/pirateal/MatrixFlow/actions/runs/51713059225). Each tile size ran on its own Ubuntu hosted runner, with 15 repeats and alternating A/B timing order. All six size jobs compiled, passed smoke exactness and completed their benchmarks. Every measured pair reported `exact_match=true`.

| Tiles/axis | Computed kernel | Precomputed kernel | Speedup |
|---:|---:|---:|---:|
| 8 | 0.792531 ms | 0.807649 ms | 0.9813× |
| 12 | 4.175690 ms | 4.008648 ms | 1.0417× |
| 16 | 13.395887 ms | 12.779027 ms | 1.0483× |
| 20 | 30.461935 ms | 29.913571 ms | 1.0183× |
| 22 | 35.127776 ms | 34.936198 ms | 1.0055× |
| 24 | 46.861376 ms | 46.838578 ms | 1.0005× |
| **Geometric mean** | — | — | **1.0157×** |

This replication's geometric mean favours precomputation by about 1.6%, but its per-size pattern differs from the dedicated GCC run above: the side-8 case regressed and the side-12/16 cases gained more. This reinforces the conservative decision: the effect is modest and workload/runner-sensitive. Keep the precomputed path optional; do not switch the default kernel based on this result.
