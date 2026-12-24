# Pass 43 — Specialized GF(16) Squaring in the S-box

## Objective

The inverse-affine S-box computes \(x^{14}=x^2 x^4 x^8\) in GF(16). Squaring in GF(16) is linear over GF(2), so Pass43 replaces the three general-form square calls with the fixed map:

\[
(a_0,a_1,a_2,a_3)^2 =
(a_0\oplus a_2,\ a_2,\ a_1\oplus a_3,\ a_3)
\]

The candidate still uses the two variable-by-variable GF(16) multiplications needed for \(x^{14}\). It changes no symbols or field definition.

## Exactness

- All 16 possible nibble symbols were exercised across 64 lanes with 16 offsets.
- 128 deterministic random four-plane inputs were compared against the original S-box.
- Full side-2 and side-3 4D lattice outputs were compared byte-for-byte against the original optimized kernel.
- Side-2 also checked against the independent scalar oracle.
- GCC and MSVC exactness tests and all six size cases passed in [Pass43 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51599390650).

## Results — Linux/GCC

Four iterations, five interleaved timed repeats; median milliseconds.

| Tiles per axis | Original S-box ms | Linear-square S-box ms | Original / candidate |
|---:|---:|---:|---:|
| 8 | 0.584572 | 0.580245 | 1.0075× |
| 12 | 3.030909 | 3.043407 | 0.9959× |
| 16 | 9.783978 | 10.502509 | 0.9316× |
| 20 | 24.307961 | 24.301472 | 1.0003× |
| 22 | 34.390585 | 34.477174 | 0.9975× |
| 24 | 50.249399 | 50.867781 | 0.9878× |

Geometric-mean ratio: **0.9864×**, about **1.36% slower**.

## Results — Windows/MSVC

| Tiles per axis | Original S-box ms | Linear-square S-box ms | Original / candidate |
|---:|---:|---:|---:|
| 8 | 0.896900 | 0.897300 | 0.9996× |
| 12 | 4.407500 | 4.416900 | 0.9979× |
| 16 | 14.197400 | 14.847500 | 0.9562× |
| 20 | 34.232300 | 33.823900 | 1.0121× |
| 22 | 50.358900 | 50.903200 | 0.9893× |
| 24 | 70.975400 | 70.868100 | 1.0015× |

Geometric-mean ratio: **0.9926×**, about **0.74% slower**.

## Engineering decision

The linear squaring identity is mathematically valid and fully verified, but it does not produce a useful speed gain in the compiled kernel. Both toolchains are already optimizing the existing inlined square calls effectively. **Keep the original S-box in the production path.** Retain this candidate as an exact, measured experiment rather than adding more implementation complexity for a neutral or slightly negative result.

The next experiment tests a direct Boolean algebraic-normal-form network for the 4-bit S-box. That may expose more compiler-friendly AND/XOR logic than the full GF(16) inverse chain.

## Reproduction

Run \`run_fp4_weighted_4d_square_sbox_windows.bat\` from this directory. It builds with MSVC when available, otherwise MinGW GCC, and executes the exactness checks plus six working-set sizes.
