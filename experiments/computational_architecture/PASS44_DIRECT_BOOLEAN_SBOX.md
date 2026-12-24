# Pass 44 — Direct Boolean Algebraic-Normal-Form S-box

## Objective

The current bit-sliced S-box computes a GF(16) inverse and affine transform using a finite-field multiplication chain. Pass44 expresses the same four-bit S-box directly as four algebraic-normal-form (ANF) Boolean functions, evaluated in parallel across all 64 lanes of a tile.

The implementation shares ten non-linear monomials across the four output functions. Each monomial is a bitwise AND of 64 node lanes; the output functions combine those planes using XOR. The S-box mapping is unchanged.

## Exactness

- All 16 nibble values are exercised across 64 lanes for 16 rotating patterns.
- 256 deterministic random bit-plane inputs are compared against the original GF(16) inverse-chain S-box.
- Full side-2 and side-3 4D lattice outputs are checked against the original optimized kernel.
- Side-2 also checks the independent scalar byte oracle.
- The initial Linux/GCC and Windows/MSVC exactness tests and six-size sweeps passed in [Pass44 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51599752408).

## Initial full-lattice benchmark

Four iterations and five interleaved timed repeats per implementation. Values are median milliseconds. Ratios are inverse-chain time divided by ANF time.

### Linux/GCC

| Tiles per axis | Inverse-chain ms | ANF ms | Speed ratio |
|---:|---:|---:|---:|
| 8 | 0.825609 | 0.783076 | 1.0543× |
| 12 | 4.320583 | 4.120915 | 1.0485× |
| 16 | 13.957192 | 13.463776 | 1.0366× |
| 20 | 33.712028 | 32.070770 | 1.0512× |
| 22 | 49.541028 | 47.098475 | 1.0519× |
| 24 | 70.740646 | 67.221931 | 1.0523× |

Geometric-mean speed ratio: **1.0491×**, approximately **4.91% faster**.

### Windows/MSVC

| Tiles per axis | Inverse-chain ms | ANF ms | Speed ratio |
|---:|---:|---:|---:|
| 8 | 1.629400 | 1.316000 | 1.2381× |
| 12 | 5.038600 | 4.716500 | 1.0683× |
| 16 | 18.941300 | 18.996000 | 0.9971× |
| 20 | 38.883200 | 36.522100 | 1.0646× |
| 22 | 57.098900 | 54.998700 | 1.0382× |
| 24 | 79.420000 | 75.380700 | 1.0536× |

Geometric-mean speed ratio: **1.0741×**, approximately **7.41% faster**. One mid-sized working set was essentially tied; the other five improved.

## Production-source integration

The first benchmark used an independent experiment implementation. The exact ANF function has since been integrated into the main weighted 4D source as \`sbox_anf\`, with a separate callable \`run_bits_optimized_anf\`. The existing \`sbox\`, \`run_bits\`, and \`run_bits_optimized\` paths remain unchanged as differential references.

The Pass44 benchmark is now wired to call the integrated production function directly, and the test asserts \`production_anf_kernel_exact=true\`. The follow-up integrated-source GCC/MSVC validation is tracked by [Pass44 workflow run #4](https://github.com/pirateal/MatrixFlow/actions/runs/51600019624).

The integrated Linux/GCC rerun completed successfully. Every size reported \`production_anf_kernel_exact=true\`; the geometric-mean ratio of inverse-chain over ANF is **1.0605×**, a **6.05% speed improvement**.

| Tiles per axis | Inverse-chain ms | Integrated ANF ms | Speed ratio |
|---:|---:|---:|---:|
| 8 | 0.885599 | 0.829415 | 1.0677× |
| 12 | 4.552879 | 4.310879 | 1.0561× |
| 16 | 14.760749 | 14.050570 | 1.0505× |
| 20 | 35.630602 | 33.628531 | 1.0595× |
| 22 | 53.643322 | 50.678578 | 1.0585× |
| 24 | 76.432193 | 71.381052 | 1.0708×

The integrated Windows/MSVC rerun also completed successfully. Every working set reported \`production_anf_kernel_exact=true\`; the geometric-mean speed ratio is **1.0567×**, or **5.67% faster**.

| Tiles per axis | Inverse-chain ms | Integrated ANF ms | Speed ratio |
|---:|---:|---:|---:|
| 8 | 0.922700 | 0.856700 | 1.0770× |
| 12 | 4.516700 | 4.265700 | 1.0588× |
| 16 | 14.367200 | 13.611700 | 1.0555× |
| 20 | 34.231700 | 32.657900 | 1.0482× |
| 22 | 50.009300 | 47.627300 | 1.0500× |
| 24 | 71.326000 | 67.859500 | 1.0511×

Both toolchains now confirm a consistent improvement in the integrated function. The ANF S-box is suitable as the preferred 4D optimized callable, while the original inverse-chain function remains available as the oracle/reference.


## Engineering interpretation

This is the strongest arithmetic optimization from the latest passes. It replaces the general inverse/multiplication chain with a compact AND/XOR network, without changing field semantics or the 4-bit node representation. It is an exact logic transformation, not approximation or compression.

The measurements are CPU microbenchmark results on GitHub-hosted runners, not measurements on the local i5-10400. The two reference kernels remain available so this path can be compared on the actual target hardware before making it the default in more callers.

## Reproduction

Run \`run_fp4_weighted_4d_anf_sbox_windows.bat\` from this directory. It builds with MSVC when available, otherwise MinGW GCC, runs the exactness checks and then the six working-set sizes.

For a single case:

\`\`\`bat
fp4_weighted_4d_anf_sbox.exe --tiles 16 --iterations 4 --repeats 5
\`\`\`
