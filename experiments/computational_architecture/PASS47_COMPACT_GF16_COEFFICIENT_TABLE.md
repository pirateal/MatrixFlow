# Pass 47 — Compact GF(16) Coefficient-Residue Table

## Objective

The weighted 4D lattice uses eight direction-specific GF(16) coefficients per tile. The original coefficient function evaluates:

\[
c(a,b,c,d,\mathrm{dir}) =
1 + ((3a+5b+7c+11d+2\,\mathrm{dir}) \bmod 15)
\]

The coefficient depends on the tile's **global 4D grid coordinate**, not on a node's local position within a 64-node tile. A first draft incorrectly indexed the table by local node coordinates; the side-3 exactness check caught the mismatch before any timings were accepted.

The corrected implementation factors the coordinate expression into one residue:

\[
r=(3a+5b+7c+11d)\bmod 15
\]

and uses a compile-time \(15\times8\) byte table:

\[
T[r,\mathrm{dir}] = 1+((r+2\,\mathrm{dir})\bmod 15)
\]

The full table occupies exactly **120 bytes**. One residue is computed per tile per timestep, then eight coefficient values are loaded from this tiny table.

## Exactness

- All 120 residue/direction entries were checked.
- The residue-reduced table was compared against the original coefficient formula across all coordinate tuples in the range \(0\ldots31\) on each axis and all eight directions.
- The complete lattice output was checked against the formula-driven ANF kernel at side 2 and side 3.
- Side 2 was also checked against the independent scalar byte oracle.
- GCC and MSVC compilation, exactness tests, and six-size sweeps all passed in [Pass47 workflow run #4](https://github.com/pirateal/MatrixFlow/actions/runs/51602997236).

## Linux/GCC results

Four recurrence iterations, five interleaved timed repeats; median milliseconds. The ratio is formula-path time divided by table-path time.

| Tiles per axis | Nodes | Formula ms | 120-byte table ms | Speedup |
|---:|---:|---:|---:|---:|
| 8 | 262,144 | 0.550102 | 0.503552 | 1.0924× |
| 12 | 1,327,104 | 2.898811 | 2.698932 | 1.0741× |
| 16 | 4,194,304 | 9.291300 | 8.717253 | 1.0659× |
| 20 | 10,240,000 | 22.528335 | 20.922867 | 1.0767× |
| 22 | 14,992,384 | 33.688687 | 31.341250 | 1.0749× |
| 24 | 21,233,664 | 46.966974 | 43.639192 | 1.0763×

Geometric-mean speed ratio: **1.0767×**, or approximately **7.67% faster**.

## Windows/MSVC results

| Tiles per axis | Nodes | Formula ms | 120-byte table ms | Speedup |
|---:|---:|---:|---:|---:|
| 8 | 262,144 | 0.633700 | 0.563600 | 1.1244× |
| 12 | 1,327,104 | 3.084200 | 2.772600 | 1.1124× |
| 16 | 4,194,304 | 9.993800 | 8.893100 | 1.1238× |
| 20 | 10,240,000 | 25.063900 | 23.387900 | 1.0717× |
| 22 | 14,992,384 | 36.717900 | 34.581600 | 1.0618× |
| 24 | 21,233,664 | 53.322700 | 48.498900 | 1.0995×

Geometric-mean speed ratio: **1.0986×**, or approximately **9.86% faster**.

All six working sets improved on both compilers. The table's 120 bytes are negligible compared with the lattice state; no per-tile topology schedule or large coefficient array is stored.

## Production integration

The exact table path is now the preferred implementation behind \`run_bits_optimized_anf()\`. The original formula-driven kernel remains available as \`run_bits_optimized_anf_formula()\` for differential tests and future comparisons.

The Pass45 packed end-to-end benchmark calls the preferred entry point, so its byte-to-bitplane conversion, weighted 4D computation, and decode all exercise the residue-table implementation. The optional Pass46 shared-XOR S-box path also uses the same coefficient table so future S-box comparisons keep the coefficient computation constant.

## Engineering interpretation and limits

This is a useful arithmetic-scheduling optimization: it does not alter the GF(16) field, weights, topology, or node values. It removes repeated modulo work from the inner directional loop with a cache-resident 120-byte lookup.

The results are hosted CPU microbenchmarks, not measurements on the local i5-10400. The 7.67–9.86% gains should be rechecked locally before choosing compiler- or CPU-specific dispatch thresholds.

## Reproduction

Run \`run_fp4_weighted_4d_precomputed_coefficients_windows.bat\` from this directory. It compiles with MSVC when available, otherwise MinGW GCC; checks the compact table and scalar lattice output; then benchmarks tile sides 8, 12, 16, 20, 22 and 24.

For a single case:

\`\`\`bat
fp4_weighted_4d_precomputed_coefficients.exe --tiles 16 --iterations 4 --repeats 5
\`\`\`
