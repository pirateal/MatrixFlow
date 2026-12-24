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

The side-2 smoke test passed on Linux/GCC. The first native Windows attempt exposed a missing transitive source in the direct-fetch build; the workflow was corrected to fetch Pass35's shared source. The corrected Windows/MSVC rerun is [Pass45 workflow run #2](https://github.com/pirateal/MatrixFlow/actions/runs/51600519863).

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

## Interpretation

The ANF S-box improvement carries through the full conversion-inclusive workload. The complete packed route remains roughly 11.7–11.9× faster than the explicit AVX2 byte reference in this specific weighted 4D recurrence, while ANF improves resident bit-sliced execution by about 18.7% over the original Pass14 loop.

These are hosted EPYC results, not measurements on the local i5-10400. The Windows/MSVC rerun is needed before treating the same end-to-end gain as cross-compiler confirmed. The local Windows launcher is provided for target-machine measurements.

## Reproduction

Run \`run_fp4_weighted_4d_anf_packed_e2e_windows.bat\` from this directory. It builds with MSVC when available, otherwise MinGW GCC, runs an exactness smoke test, and then measures tile sides 8, 12, 16, 20, 22 and 24.

For a single case:

\`\`\`bat
fp4_weighted_4d_anf_packed_e2e.exe --tiles 16 --iterations 4 --repeats 5
\`\`\`
