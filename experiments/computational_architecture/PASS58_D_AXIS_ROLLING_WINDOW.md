# Pass58 — Sliding d-Axis Register Window

## Objective

Pass58 changes the d-axis neighbour dataflow instead of creating a separate per-tile staging array.

For each contiguous row of d tiles, the rolling candidate maintains three P4 values:
- previous: the negative-d neighbour,
- center: the tile currently being computed,
- positive: the positive-d neighbour.

After each tile, center becomes the next tile's previous neighbour, positive becomes the next center, and one new positive tile is loaded. The first tile is retained for the periodic wrap at the end of the row. This allows each row tile to be reused as its adjacent tile's d-axis neighbour.

The factorial benchmark compares ordinary versus 64-byte-aligned arrays and direct versus rolling d-axis reads.

## Exactness and CI

- All four variants are compared byte-for-byte against the preferred serial Pass47/ANF result before timing is accepted.
- Side-2 cases are additionally compared with the independent decoded scalar byte oracle.
- Tests cover sides 2, 3 and 4, including the periodic wrap and the smallest supported row.
- Linux/GCC and Windows/MSVC compilation, exactness tests and six-size benchmark sweeps passed in [Pass58 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51708423829).
- All 24 timed rows report exact_match=true and retain the 120-byte coefficient table.

## Method

Each case performs four recurrence iterations with seven timed repeats. The median is reported, and measurement order rotates among standard-direct, aligned-direct, standard-rolling and aligned-rolling variants. Lattice sides are 8, 12, 16, 20, 22 and 24.

Gain is standard-direct time divided by candidate time; values above 1 are faster. The same row-major pointer kernel is used for all four variants. The only changed factors are array alignment and reuse of d-axis tiles in the sliding window.

## Linux/GCC

| Tiles/axis | Alignment only | Rolling d window | Alignment + rolling |
|---:|---:|---:|---:|
| 8 | 1.0149× | 1.0191× | 1.0021× |
| 12 | 1.0020× | 1.0051× | 1.0126× |
| 16 | 0.9944× | 1.0040× | 0.9979× |
| 20 | 1.0446× | 1.0546× | 1.0274× |
| 22 | 1.0036× | 1.0181× | 1.0108× |
| 24 | 1.0051× | 1.0151× | 1.0099× |
| **Geometric mean** | **1.0107×** | **1.0192×** | **1.0101×** |

The rolling d-axis window is about **1.92% faster** geometrically on this GCC runner. Its strongest result is side 20 at 5.46% faster. The gain is positive at all six tested sizes, although the side-16 gain is only 0.40%.

Combining 64-byte alignment with the rolling window did not improve on rolling alone; it averaged only 1.01% faster than the standard direct baseline.

## Windows/MSVC

| Tiles/axis | Alignment only | Rolling d window | Alignment + rolling |
|---:|---:|---:|---:|
| 8 | 1.0008× | 0.9502× | 0.9489× |
| 12 | 0.9916× | 0.9376× | 0.9395× |
| 16 | 1.0249× | 0.9627× | 0.9644× |
| 20 | 1.0122× | 0.9476× | 0.9548× |
| 22 | 1.0322× | 0.8613× | 0.8367× |
| 24 | 0.9779× | 0.9488× | 0.9317× |
| **Geometric mean** | **1.0064×** | **0.9341×** | **0.9283×** |

The rolling d-axis window is about **6.59% slower** geometrically on this MSVC runner. The largest regression is side 22 at about 13.9% slower. Alignment alone is effectively neutral (+0.64% geometrically), and combining alignment with the rolling window does not recover the loss.

## Interpretation and decision

1. The sliding window reduces logically repeated neighbour reads, and GCC converts that reuse into a small speedup.
2. MSVC does not benefit from the same register-window dataflow. Its performance drops sharply at some working-set sizes, which may reflect extra register movement or spills; no assembly-level or hardware-counter evidence was collected to identify the exact cause.
3. The aligned + rolling combination is weaker than rolling alone on GCC and substantially slower on MSVC.
4. The results are hosted-runner measurements, not target i5-10400 timings.

**Decision: keep Pass58 as a GCC research candidate only; do not promote it to the cross-platform default.** The serial Pass47/ANF reference and optional Pass51 parallel path remain unchanged.

The next investigation should focus on compiler-specific generated code and a narrower register window, rather than adding more local staging. A local Windows run on the i5-10400 is required before deciding whether this GCC-style dataflow is useful on the target hardware.

## Reproduction

Run run_fp4_weighted_4d_d_rolling_window_windows.bat from this directory. It builds with MSVC when available, otherwise MinGW GCC, executes scalar-oracle/exactness tests and benchmarks all four factorial variants across six lattice sizes.
