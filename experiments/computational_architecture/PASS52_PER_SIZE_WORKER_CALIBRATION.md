# Pass52 — Per-Size Worker Calibration and Safe Recommendations

## Objective

Pass52 measures six worker candidates for each lattice size using the Pass51 bounded-loop partition kernel. The intent is to stop assuming a single fixed worker count and instead produce a size-specific calibration profile.

Candidates are 1, 2, 4, 6, 8 and 12 workers. Each case uses four recurrence iterations and five timed repeats in CI; every measured output is checked byte-for-byte against the serial Pass47/ANF reference. Side-2 tests also compare against the independent scalar byte oracle.

## Safety rule for recommendations

Oversubscribed worker counts remain in the measurement table so the benchmark can show how they behave. However, the recommendation is chosen only from candidates no greater than std::thread::hardware_concurrency(). If that API returns zero, the safe candidate limit falls back to one worker.

The best eligible candidate is recommended only when its median speedup over serial is at least 1.05 (a 5% gain). Otherwise Pass52 recommends one worker. This is a benchmark-derived recommendation only; it does not change the MatrixFlow production dispatcher.

## Validation

Both GCC/Linux and MSVC/Windows passed compilation, scalar-oracle/differential tests and the full calibration sweep in [Pass52 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51704111531).

Each hosted job exposed four logical processors. All 36 timing records per host returned exact_match=true and retained the 120-byte Pass47 coefficient table.

## Linux/GCC profile

Four iterations, five repeats, median timings. Each cell is speedup relative to the serial path. The runner exposed four logical processors, so only 1, 2 and 4 workers were eligible for recommendations.

| Tiles per axis | 1 worker | 2 workers | 4 workers | 6 workers | 8 workers | 12 workers | Recommended |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.000× | 1.202× | 0.946× | 0.810× | 0.780× | 0.624× | **2** |
| 12 | 1.000× | 1.865× | 1.545× | 1.363× | 1.431× | 1.340× | **2** |
| 16 | 1.000× | 1.850× | 1.585× | 1.575× | 1.427× | 1.717× | **2** |
| 20 | 1.000× | 1.969× | 1.563× | 1.674× | 1.822× | 1.796× | **2** |
| 22 | 1.000× | 1.961× | 1.621× | 1.792× | 1.950× | 1.938× | **2** |
| 24 | 1.000× | 1.946× | 1.723× | 1.716× | 1.816× | 1.995× | **2** |

The raw fastest result at side 24 was 12 workers, but this was oversubscribed on the four-logical-processor runner and therefore was not eligible for recommendation. Two workers remained the best eligible candidate at every tested size.

## Windows/MSVC profile

The Windows runner also exposed four logical processors. Only 1, 2 and 4 workers were eligible for recommendations.

| Tiles per axis | 1 worker | 2 workers | 4 workers | 6 workers | 8 workers | 12 workers | Recommended |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.000× | 0.698× | 0.776× | 0.691× | 0.608× | 0.490× | **1** |
| 12 | 1.000× | 1.268× | 1.389× | 1.245× | 1.313× | 1.215× | **4** |
| 16 | 1.000× | 1.161× | 1.509× | 1.311× | 1.416× | 1.381× | **4** |
| 20 | 1.000× | 1.249× | 1.683× | 1.349× | 1.585× | 1.648× | **4** |
| 22 | 1.000× | 1.679× | 1.707× | 1.433× | 1.671× | 1.668× | **4** |
| 24 | 1.000× | 1.424× | 1.723× | 1.540× | 1.712× | 1.694× | **4** |

The smallest lattice was slower with every multi-worker candidate, so the 5% rule correctly selected the serial path. For the larger lattices, four workers produced a reliable measured improvement on this MSVC runner.

## Interpretation

1. Worker count is not a single global constant. The best tested setting varies by compiler and lattice size.
2. On this GCC host, two workers consistently led the eligible candidates.
3. On this MSVC host, the serial path was best for side 8, while four workers led from side 12 upward.
4. The 5% threshold avoids selecting a parallel setting for marginal/noisy wins.
5. The logical-processor cap prevents a four-thread host from recommending eight or twelve workers, while still preserving oversubscription measurements for analysis.

## Decision

Keep Pass51 as the optional parallel implementation and use Pass52 to calibrate candidate worker counts on the target machine. Do not hard-code the GitHub-hosted profile into MatrixFlow and do not change the serial default.

The actual Windows PC is an i5-10400 with six physical cores and twelve logical processors. Run the included local launcher there before creating a machine-specific profile. That run will be the first meaningful basis for the target CPU's 1/2/4/6/8/12 worker policy.

## Reproduction

Run run_fp4_weighted_4d_worker_calibration_windows.bat from this directory. It builds with MSVC when available, otherwise MinGW GCC, runs exactness and scalar-oracle tests, then profiles lattice sides 8, 12, 16, 20, 22 and 24.

The output profile is written to pass52_windows_worker_calibration.jsonl.
