# Pass55 — Innermost d-Axis Compile-Time Unrolling

## Objective

Pass55 evaluates compile-time unrolling of the contiguous innermost d axis in the weighted heterogeneous 4D FP4 recurrence. Candidate factors are 1, 2, 4 and 8. The recurrence, row-major tile storage, Pass47 120-byte coefficient table and Pass44 ANF S-box remain unchanged.

The tile body is expanded directly at compile time for each lane in the unrolled group. A scalar tail handles lattice sides not divisible by the chosen factor.

## Benchmark corrections

The first two Pass55 drafts were not used for the final decision:
- The initial helper-call implementation added per-tile function-call cost.
- A subsequent forced-inline version still recalculated the full 4D tile index for each tile instead of matching the reference's incremental indexing.

The final tested version expands the tile body directly and calculates a row base once, then adds the innermost d offset. Only the final corrected run is used in this report.

## Exactness and CI

- Every unrolled candidate is compared byte-for-byte against the preferred serial Pass47/ANF implementation before its timing is accepted.
- Side-2 cases also compare against the independent decoded scalar byte oracle.
- Sides 2, 3 and 4 exercise factors 1, 2, 4 and 8, including scalar tails.
- Both GCC/Linux and MSVC/Windows compile, exactness and benchmark jobs passed in [corrected Pass55 workflow run](https://github.com/pirateal/MatrixFlow/actions/runs/51707173380).
- All 48 timing rows reported exact_match=true and retained the 120-byte coefficient table.

## Method

Each benchmark performs four recurrence iterations and seven timed repeats, reporting median milliseconds. The serial preferred kernel is the denominator. The benchmark tests lattice sides 8, 12, 16, 20, 22 and 24.

Speedup is serial median divided by candidate median. Values above 1 favour the candidate.

## Linux/GCC results

| Tiles/axis | Unroll 1 | Unroll 2 | Unroll 4 | Unroll 8 | Best factor |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.9076× | 0.9559× | 1.0123× | 1.0313× | 8 |
| 12 | 0.9446× | 0.9716× | 1.0158× | 1.0366× | 8 |
| 16 | 0.9546× | 0.9541× | 0.9959× | 0.8940× | 4 |
| 20 | 0.9483× | 0.9883× | 1.0202× | 0.9094× | 4 |
| 22 | 0.9379× | 0.9745× | 1.0198× | 0.9087× | 4 |
| 24 | 0.9494× | 1.0049× | 1.0370× | 0.9087× | 4 |

Geometric mean for a fixed factor:
- Unroll 1: 0.9403×
- Unroll 2: 0.9747×
- Unroll 4: **1.0168×**
- Unroll 8: 0.9462×

The fixed unroll-4 path is about **1.7% faster overall** on this GCC runner, with its best larger-size results around 2.0–3.7%. It is not a uniform win: side 16 is slightly slower, and unroll 8 has a large regression on sides 16–24.

## Windows/MSVC results

| Tiles/axis | Unroll 1 | Unroll 2 | Unroll 4 | Unroll 8 | Best factor |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.9503× | 0.9788× | 0.9874× | 0.8443× | 4 |
| 12 | 0.9849× | 0.9851× | 0.9878× | 0.8281× | 4 |
| 16 | 0.9970× | 0.9838× | 0.9981× | 0.8614× | 4 |
| 20 | 0.9863× | 0.9943× | 0.9859× | 0.8267× | 2 |
| 22 | 0.9808× | 0.9836× | 0.9539× | 0.8418× | 2 |
| 24 | 0.8647× | 0.9220× | 0.9192× | 0.7499× | 2 |

Geometric mean for a fixed factor:
- Unroll 1: 0.9596×
- Unroll 2: 0.9743×
- Unroll 4: 0.9717×
- Unroll 8: 0.8246×

No fixed unroll factor improves the Windows/MSVC reference. Unroll 8 is particularly harmful, consistent with excessive code expansion and instruction-cache pressure. The unroll-4 candidate is close to neutral at some sizes but slower overall.

## Interpretation and decision

1. Unrolling can reduce loop overhead for GCC, especially at larger lattice sizes, but the gain is small.
2. MSVC does not benefit from the same unroll factor. Its best factor changes with lattice size, and even its best-per-size selection remains slower geometrically.
3. Unroll 8 is not portable and has a substantial Windows regression.
4. The experiment is a separate candidate and does not replace the serial reference or the Pass51 optional worker path.

**Decision: do not promote a fixed unroll factor.** Keep Pass55 as an experimental compiler-specific candidate. The GCC unroll-4 result is worth retesting on the target i5-10400, but it is not a cross-platform MatrixFlow default.

## Reproduction

Run run_fp4_weighted_4d_d_unroll_windows.bat from this directory. It builds with MSVC when available, otherwise MinGW GCC, executes the scalar-oracle/exactness matrix, and benchmarks all four factors across six lattice sizes.
