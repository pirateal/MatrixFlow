# Pass 42 — Precomputed GF(16) Constant-Multiply Matrix

## Objective

The weighted 4D bit-sliced kernel applies a coordinate-dependent GF(16) constant multiplier to each of eight directional neighbour terms. Pass42 tested whether replacing the existing compact \`xtime\` recurrence with a precomputed 4×4 binary linear-map representation would reduce work.

For a fixed field coefficient \(c\), multiplication \(x \mapsto c x\) is linear over GF(2). The candidate therefore precomputes, for each of the 16 field coefficients and each of the four output planes, a four-bit mask selecting the input planes to XOR.

## Exactness

- The mask table is derived from the repository's GF(16) scalar multiplier.
- Side-2 smoke compares the full lattice result to the independent scalar byte oracle.
- Side-3 checks periodic boundaries and compares the matrix-multiplier kernel byte-for-byte to the optimized reference kernel.
- Every timed working set checks exact equality before accepting timings.
- All exactness tests passed on Linux/GCC and Windows/MSVC in [Pass42 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51598988006).

## Six-size results — Linux/GCC

All cases use four iterations and five interleaved timed repeats. Values are median milliseconds. Ratio is current implementation time divided by candidate time; values below 1 mean the candidate is slower.

| Tiles per axis | Current xtime ms | Matrix-mask ms | Current / matrix |
|---:|---:|---:|---:|
| 8 | 0.963975 | 1.616028 | 0.5965× |
| 12 | 5.062423 | 8.329996 | 0.6077× |
| 16 | 16.099026 | 26.625570 | 0.6046× |
| 20 | 38.924463 | 64.397850 | 0.6044× |
| 22 | 57.077778 | 94.677870 | 0.6029× |
| 24 | 81.292751 | 134.256732 | 0.6055× |

The matrix-mask candidate is approximately **1.65× slower** across these cases.

## Six-size results — Windows/MSVC

| Tiles per axis | Current xtime ms | Matrix-mask ms | Current / matrix |
|---:|---:|---:|---:|
| 8 | 0.624300 | 2.493500 | 0.2504× |
| 12 | 3.053000 | 12.714500 | 0.2401× |
| 16 | 9.944800 | 39.627500 | 0.2510× |
| 20 | 23.477900 | 97.222000 | 0.2415× |
| 22 | 36.645100 | 144.997800 | 0.2527× |
| 24 | 50.534500 | 206.934300 | 0.2442× |

The matrix-mask candidate is approximately **4× slower** on this MSVC runner.

## Engineering decision

**Do not integrate the matrix-mask multiplier into the production kernel.** The representation is algebraically exact, but the four conditional plane selections per output bit introduce more overhead than the existing compact four-step xtime recurrence. Both compilers strongly favour the existing implementation.

The experiment remains as a negative result in the benchmark archive. This is useful: it rules out a seemingly attractive precomputed linear transform for this execution layout, rather than assuming that fewer conceptual field operations necessarily mean fewer machine instructions.

## Reproduction

Run \`run_fp4_weighted_4d_matrix_multiplier_windows.bat\` from this directory. It compiles with MSVC when available, otherwise MinGW GCC, checks side 2 and side 3, and runs six working-set sizes.

For one case:

\`\`\`bat
fp4_weighted_4d_matrix_multiplier.exe --tiles 16 --iterations 4 --repeats 5
\`\`\`
