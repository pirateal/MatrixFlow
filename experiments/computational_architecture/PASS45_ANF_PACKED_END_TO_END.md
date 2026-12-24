# Pass 45 — End-to-End Packed 4D Lattice with the ANF S-box

## Objective

Pass44 showed that the direct Boolean ANF S-box improves the resident bit-sliced kernel. Pass45 checks whether that gain survives the full conversion path:

1. Start from byte-per-node state and input.
2. Pack both arrays into four 64-bit planes per 64-node tile.
3. Execute the heterogeneous weighted 4D lattice using \`run_bits_optimized_anf\`.
4. Decode the final bit planes back to byte-per-node output.

The comparison includes the explicit AVX2 byte kernel, the original Pass14 resident bit-sliced kernel, the ANF resident kernel, and the complete ANF pack/compute/unpack path.

## Exactness

Every measured size checks:
- AVX2 byte output against the independent scalar byte oracle.
- Pass14 resident bit-sliced output against that same scalar oracle.
- ANF resident bit-sliced output against that same scalar oracle.
- Full ANF pack/compute/unpack output against that same scalar oracle.

The side-2 smoke test passed on Linux/GCC. The first native Windows attempt exposed a missing transitive source in the direct-fetch build. The workflow was corrected to fetch Pass35's shared source; the corrected GCC/MSVC rerun passed in [Pass45 workflow run #2](https://github.com/pirateal/MatrixFlow/actions/runs/51600519863).

## Linux/GCC full sweep

Runner: AMD EPYC 9V45 96-Core Processor, 16 logical processors exposed to the job, 32 MiB L3. One benchmark thread. Four recurrence iterations, five interleaved timed repeats, median milliseconds.

| Tiles per axis | Nodes | AVX2 byte ms | Pass14 resident ms | ANF resident ms | ANF pack+compute+unpack ms | AVX2 / ANF E2E |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 262,144 | 13.873 | 0.986 | 0.867 | 1.175 | 11.80× |
| 12 | 1,327,104 | 70.366 | 5.183 | 4.337 | 5.922 | 11.88× |
| 16 | 4,194,304 | 222.403 | 16.413 | 13.706 | 18.914 | 11.76× |
| 20 | 10,240,000 | 544.000 | 40.311 | 33.572 | 46.282 | 11.75× |
| 22 | 14,992,384 | 797.463 | 58.689 | 49.101 | 67.511 | 11.81× |
| 24 | 21,233,664 | 1,131.017 | 83.902 | 70.020 | 96.696 | 11.70× |

Geometric-mean ratios:
- Pass14 resident / ANF resident: **1.1870×**, approximately **18.7% faster**.
- AVX2 byte / full ANF end-to-end: **11.784×**.

For the largest side-24 case, the byte state+input payload is about 40.5 MiB and the bit-plane state+input payload is about 20.25 MiB. The four-plane representation halves that two-array payload. It does not include output buffers or all temporary storage.

All six cases reported exact equality. The Linux measurements are archived in the \`matrixflow-pass45-linux-anf-packed-e2e\` artifact from run #2.

## Windows/MSVC full sweep

The corrected native Windows run passed compilation, exactness smoke, and all six working sets in [Pass45 workflow run #2](https://github.com/pirateal/MatrixFlow/actions/runs/51600519863).

Runner: hosted Windows x64, 16 logical processors exposed to the job, L1 data 32 KiB, L2 1 MiB, L3 32 MiB. Four recurrence iterations and five interleaved timed repeats.

| Tiles per axis | AVX2 byte ms | Pass14 resident ms | ANF resident ms | ANF pack+compute+unpack ms | AVX2 / ANF E2E |
|---:|---:|---:|---:|---:|---:|
| 8 | 12.340 | 0.895 | 0.810 | 1.056 | 11.69× |
| 12 | 62.163 | 4.963 | 4.182 | 5.490 | 11.32× |
| 16 | 195.974 | 15.312 | 13.195 | 17.185 | 11.40× |
| 20 | 478.746 | 36.980 | 31.853 | 41.499 | 11.54× |
| 22 | 700.898 | 53.906 | 46.555 | 60.845 | 11.52× |
| 24 | 990.345 | 76.506 | 65.991 | 86.468 | 11.45×

Geometric-mean ratios:
- Pass14 resident / ANF resident: **1.1546×**, about **15.5% faster**.
- AVX2 byte / full ANF end-to-end: **11.487×**.

All six cases reported exact output equality. The complete Linux and Windows benchmark artifacts are retained under their respective names from run #2.

## Pass47 coefficient-table default — refreshed end-to-end validation

After Pass47 promoted the 120-byte coefficient-residue table behind \`run_bits_optimized_anf()\`, Pass45 was rerun with an explicit \`production_coeff_table_anf=true\` result flag and an assertion that the coefficient table is exactly 120 bytes. All six sizes passed exact equality in [Pass45 workflow run #9](https://github.com/pirateal/MatrixFlow/actions/runs/51603802519).

This run landed on 32 MiB L3 hosted runners with 16 logical processors exposed to each job.

### Linux/GCC

| Tiles per axis | AVX2 byte ms | Pass14 resident ms | Preferred ANF resident ms | Full packed E2E ms | AVX2 / ANF E2E |
|---:|---:|---:|---:|---:|---:|
| 8 | 13.978 | 0.991 | 0.817 | 1.250 | 11.18× |
| 12 | 70.191 | 5.161 | 3.975 | 5.549 | 12.65× |
| 16 | 221.977 | 16.450 | 12.623 | 17.931 | 12.38× |
| 20 | 543.536 | 40.145 | 30.635 | 43.293 | 12.55× |
| 22 | 796.573 | 58.833 | 45.134 | 63.452 | 12.55× |
| 24 | 1,132.431 | 83.765 | 64.327 | 91.707 | 12.35×

Geometric means: **12.267×** AVX2 versus full ANF end-to-end; **1.288×** Pass14 versus preferred ANF resident.

### Windows/MSVC

| Tiles per axis | AVX2 byte ms | Pass14 resident ms | Preferred ANF resident ms | Full packed E2E ms | AVX2 / ANF E2E |
|---:|---:|---:|---:|---:|---:|
| 8 | 15.924 | 1.145 | 0.916 | 1.266 | 12.57× |
| 12 | 80.124 | 6.370 | 4.911 | 6.515 | 12.30× |
| 16 | 266.550 | 20.664 | 16.621 | 26.763 | 9.96× |
| 20 | 626.102 | 48.024 | 36.939 | 49.509 | 12.65× |
| 22 | 933.052 | 73.625 | 55.044 | 72.879 | 12.80× |
| 24 | 1,277.951 | 98.233 | 76.955 | 101.606 | 12.58×

Geometric means: **12.099×** AVX2 versus full ANF end-to-end; **1.284×** Pass14 versus preferred ANF resident.

This is the integrated production path, including Pass41's buffer reuse/stride traversal, Pass44's ANF S-box, and Pass47's coefficient-residue lookup. It remains exact and the conversion-inclusive comparison includes AVX2 packing of both state and input plus SWAR unpacking.

## Interpretation

The ANF S-box improvement carries through the full conversion-inclusive workload. The complete packed route remains roughly 11.7–11.9× faster than the explicit AVX2 byte reference in this specific weighted 4D recurrence, while ANF improves resident bit-sliced execution by about 18.7% over the original Pass14 loop.

These are hosted EPYC results, not measurements on the local i5-10400. The Windows/MSVC rerun is needed before treating the same end-to-end gain as cross-compiler confirmed. The local Windows launcher is provided for target-machine measurements.

## Reproduction

Run \`run_fp4_weighted_4d_anf_packed_e2e_windows.bat\` from this directory. It builds with MSVC when available, otherwise MinGW GCC, runs an exactness smoke test, and then measures tile sides 8, 12, 16, 20, 22 and 24.

For a single case:

\`\`\`bat
fp4_weighted_4d_anf_packed_e2e.exe --tiles 16 --iterations 4 --repeats 5
\`\`\`
