# Pass 48 — Weighted 4D LLC Residency and Coefficient-Table Behaviour

## Objective

Pass48 measures the production weighted 4D ANF lattice around observed last-level cache (LLC) capacity boundaries. The comparison is the formula-driven coefficient path \`run_bits_optimized_anf_formula()\` against the promoted 120-byte residue-table path \`run_bits_optimized_anf()\`.

The experiment reports the logical state/input payload and the peak live payload for the four main packed lattice arrays:
- caller state;
- caller input;
- kernel's current-state copy;
- kernel's next-state buffer.

Each tile stores four 64-bit planes (32 bytes), so the four-array payload is 128 bytes per tile. The coefficient lookup table is an additional 120 bytes.

This is a payload accounting model, not a complete process RSS measurement. It excludes vector/container metadata, stack data, executable code, OS activity, and any cache lines brought in by other processes.

## Exactness and method

- Side-2 smoke validates the preferred and formula paths against the independent scalar byte oracle.
- Side-3 checks a second periodic geometry.
- Every timed case compares the full output checksum between formula and preferred paths before accepting measurements.
- All tested working sets reported \`exact_match=true\`.
- Four recurrence iterations, three interleaved timed repeats, median milliseconds.
- One benchmark thread; no hardware performance counters were collected. The experiment therefore brackets working-set sizes around reported LLC capacities but does not directly count cache misses or prove that every byte is resident.

The expanded two-platform sweep passed in [Pass48 run #2](https://github.com/pirateal/MatrixFlow/actions/runs/51604773378).

## Pass48 run #2 — 32 MiB LLC on both hosts

Both hosts exposed four logical processors to the Actions job:
- Linux/GCC: AMD EPYC 7763, 32 MiB L3.
- Windows/MSVC: AMD EPYC 9V74, 32 MiB L3.

The key crossing is between side 22 (28.60 MiB main live-buffer payload) and side 23 (34.16 MiB).

### Linux/GCC

| Tiles per axis | Nodes | Peak live payload MiB | Formula ms | Table ms | Formula / table |
|---:|---:|---:|---:|---:|---:|
| 16 | 4,194,304 | 8.00 | 15.633565 | 14.350310 | 1.0894× |
| 20 | 10,240,000 | 19.53 | 38.102478 | 34.763231 | 1.0961× |
| 22 | 14,992,384 | 28.60 | 55.613381 | 50.981411 | 1.0909× |
| 23 | 17,909,824 | 34.16 | 66.513892 | 60.569357 | 1.0981× |
| 24 | 21,233,664 | 40.50 | 79.634419 | 72.387638 | 1.1001× |
| 26 | 29,246,464 | 55.78 | 109.393275 | 99.433073 | 1.1002× |
| 32 | 67,108,864 | 128.00 | 278.403795 | 258.926634 | 1.0752× |
| 35 | 96,040,000 | 183.18 | 363.937540 | 331.618663 | 1.0975× |
| 37 | 119,946,304 | 228.78 | 454.609361 | 414.834507 | 1.0959× |
| 38 | 133,448,704 | 254.53 | 504.019431 | 461.529014 | 1.0921× |
| 39 | 148,060,224 | 282.40 | 563.957109 | 515.574948 | 1.0938× |
| 41 | 180,848,704 | 344.94 | 685.659341 | 625.916064 | 1.0954× |
| 44 | 239,878,144 | 457.53 | 906.938838 | 827.780930 | 1.0956× |
| 46 | 286,557,184 | 546.56 | 1,094.903944 | 1,001.500726 | 1.0933× |

Geometric-mean speed ratio across all 14 sizes: **1.0938×**, or approximately **9.38% faster** for the residue-table path.

### Windows/MSVC

| Tiles per axis | Nodes | Peak live payload MiB | Formula ms | Table ms | Formula / table |
|---:|---:|---:|---:|---:|---:|
| 16 | 4,194,304 | 8.00 | 15.066800 | 12.607800 | 1.1950× |
| 20 | 10,240,000 | 19.53 | 32.981200 | 29.077500 | 1.1343× |
| 22 | 14,992,384 | 28.60 | 50.183400 | 42.832600 | 1.1716× |
| 23 | 17,909,824 | 34.16 | 57.335200 | 51.203600 | 1.1197× |
| 24 | 21,233,664 | 40.50 | 68.614100 | 62.372700 | 1.1001× |
| 26 | 29,246,464 | 55.78 | 94.368800 | 82.749900 | 1.1404× |
| 32 | 67,108,864 | 128.00 | 232.338900 | 212.522500 | 1.0932× |
| 35 | 96,040,000 | 183.18 | 306.395400 | 271.557000 | 1.1283× |
| 37 | 119,946,304 | 228.78 | 408.262400 | 371.643500 | 1.0985× |
| 38 | 133,448,704 | 254.53 | 463.783000 | 406.106900 | 1.1420× |
| 39 | 148,060,224 | 282.40 | 483.031400 | 426.759800 | 1.1319× |
| 41 | 180,848,704 | 344.94 | 582.273400 | 511.584800 | 1.1382× |
| 44 | 239,878,144 | 457.53 | 768.785100 | 688.728100 | 1.1162× |
| 46 | 286,557,184 | 546.56 | 942.479100 | 834.442100 | 1.1295×

Geometric-mean speed ratio across all 14 sizes: **1.1310×**, or approximately **13.10% faster**.

Both paths retain exact output equality at every size. The table is only 120 bytes and the improvement persists across the 32 MiB crossing. There is no sharp performance cliff visible in these timings, although this is not a substitute for hardware-counter cache-miss analysis.

## Earlier 480 MiB Linux host

The first Pass48 sweep used an Intel Xeon 6975P-C runner reporting 480 MiB L3. Its sizes bracketed that cache at side 44 (457.53 MiB peak payload) and side 46 (546.56 MiB). Exactness passed on both Linux and Windows in [Pass48 run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51604423008).

On that Xeon/GCC runner, the table path was faster at all eight tested sizes from side 32 through side 46; the geometric-mean speed ratio was approximately **1.045×**. The paired Windows/AMD EPYC 9V74 runner reported 32 MiB L3 and was faster at all eight sizes above that capacity, with a geometric-mean ratio approximately **1.115×**.

A separate earlier Pass45 Linux run observed an Intel Xeon Platinum 8573C with 260 MiB L3. That was another hosted runner; no Pass48 260 MiB-boundary sweep was performed on it. Hosted runner models and cache sizes vary between jobs and workflow runs.

## Engineering conclusions

1. The 120-byte coefficient-residue table remains beneficial across working sets from 8 MiB to more than 546 MiB of peak packed-buffer payload on the tested hosts.
2. The timing benefit survives crossing the 32 MiB and 480 MiB reported LLC capacities; no abrupt change in the benefit is visible in these samples.
3. Cache payload accounting is explicit: four principal lattice arrays at 128 bytes per tile. It should not be confused with total process memory or the complete cache working set.
4. There is no performance-counter evidence here to attribute the gain to reduced cache misses. The intended direct benefit is avoiding repeated modulo-based coefficient arithmetic; cache size is the controlled context.
5. These are GitHub-hosted measurements, not local measurements on the user's i5-10400, whose L3 is 12 MiB. The local launcher supports the same sizes and reports timings on the target CPU.

## Reproduction

Run \`run_fp4_weighted_4d_llc_residency_windows.bat\` from this directory. It builds using MSVC when available, otherwise MinGW GCC; performs exactness/accounting smoke checks; and runs tile sides 16, 20, 22, 23, 24, 26, 32, 35, 37, 38, 39, 41, 44 and 46.

For a single case:

\`\`\`bat
fp4_weighted_4d_llc_residency.exe --tiles 23 --iterations 4 --repeats 3
\`\`\`
