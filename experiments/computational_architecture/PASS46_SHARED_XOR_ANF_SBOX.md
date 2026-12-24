# Pass 46 — Shared-Subexpression ANF S-box

## Objective

Pass44 introduced an exact Boolean algebraic-normal-form implementation of the 4-bit GF(16) S-box. Pass46 factors selected XOR expressions across the four output functions. The ten non-linear AND monomials remain unchanged; five XOR intermediates are reused, reducing the intended Boolean XOR count from 25 to 19.

The new implementation is exposed separately as \`sbox_anf_shared\` and \`run_bits_optimized_anf_shared\`. Pass44 remains available as the reference.

## Exactness

- All 16 input symbols were applied across 64 lanes for 16 rotating patterns.
- 512 deterministic random four-plane inputs were checked against the original GF(16) S-box and Pass44's ANF.
- Full side-2 and side-3 weighted 4D outputs were compared exactly.
- Side-2 also checked against the independent scalar byte oracle.
- Both Linux/GCC and Windows/MSVC exactness jobs and six-size sweeps passed in [Pass46 run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51601445265).

## Six-size results — Linux/GCC

Four recurrence iterations and five interleaved timed repeats; median milliseconds.

| Tiles per axis | Pass44 ANF ms | Shared ANF ms | Pass44 / shared |
|---:|---:|---:|---:|
| 8 | 0.636548 | 0.630516 | 1.0096× |
| 12 | 3.359259 | 3.330438 | 1.0087× |
| 16 | 10.733742 | 10.675793 | 1.0054× |
| 20 | 26.646577 | 26.418784 | 1.0086× |
| 22 | 39.333088 | 39.041363 | 1.0075× |
| 24 | 56.057037 | 55.336398 | 1.0130× |

Geometric-mean speed ratio: **1.0088×**, approximately **0.88% faster**.

## Six-size results — Windows/MSVC

| Tiles per axis | Pass44 ANF ms | Shared ANF ms | Pass44 / shared |
|---:|---:|---:|---:|
| 8 | 1.127600 | 1.145500 | 0.9844× |
| 12 | 5.727600 | 5.696500 | 1.0055× |
| 16 | 18.066300 | 17.876500 | 1.0106× |
| 20 | 45.370500 | 44.718700 | 1.0146× |
| 22 | 68.640200 | 66.750000 | 1.0283× |
| 24 | 92.393900 | 90.787500 | 1.0177×

Geometric-mean speed ratio: **1.0101×**, approximately **1.01% faster**. The smallest size regressed by about 1.56%; the five larger sizes improved.

## Engineering decision

The shared-XOR candidate is algebraically exact and provides a small positive geometric-mean gain on both compilers. However, the improvement is around one percent and one small working set regresses on MSVC. Keep it as an optional optimized callable, but retain Pass44 as the default ANF path until measurements on target CPUs show a repeatable benefit large enough to justify another code path.

The results reinforce a key hardware lesson: lowering abstract Boolean operation counts does not guarantee large machine-level gains. Instruction selection, dependency chains, compiler scheduling, and cache behaviour still matter.

## Reproduction

Run \`run_fp4_weighted_4d_shared_anf_sbox_windows.bat\` from this directory. It validates side 2 and side 3, then compares the two kernels over six working-set sizes.
