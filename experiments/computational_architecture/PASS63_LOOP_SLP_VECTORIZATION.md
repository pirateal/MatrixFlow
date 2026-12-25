# Pass63 — Loop Vectoriser versus SLP Factorial

## Objective

Pass63 separates GCC's loop vectoriser from its SLP (basic-block) vectoriser. The earlier Pass62 broad sweep compared a build with both vectorisers disabled against the default build. Pass63 makes the distinction explicit:

1. default: normal -O3 vectorisation;
2. no_loop_vectorize: -fno-tree-loop-vectorize, leaving SLP enabled;
3. no_slp_vectorize: -fno-tree-slp-vectorize, leaving loop vectorisation enabled;
4. no_vectorization: both loop and SLP vectorisation disabled.

The MSVC comparison is /O2 default versus /O2 /Qvec-.

## Exactness and CI

- Every variant is checked byte-for-byte against the preferred serial Pass47/ANF path before timings are accepted.
- Side-2 also checks against the independent decoded scalar byte oracle.
- All 24 Linux and 12 Windows timing records reported exact_match=true and retained the 120-byte coefficient table.
- Both Linux/GCC and Windows/MSVC jobs passed in [corrected Pass63 workflow run #2](https://github.com/pirateal/MatrixFlow/actions/runs/51711700932).

Hosted runner details:
- Linux: AMD EPYC 7763, four logical processors exposed, GCC 15.2.0.
- Windows: AMD EPYC 9V45, four logical processors exposed, MSVC 14.52.37025.

The first Pass63 attempt used -fno-tree-vectorize for the loop-only candidate. That is the umbrella vectorisation switch, not the loop-specific switch. The workflow was corrected to -fno-tree-loop-vectorize before the successful run documented here. The first run is discarded.

## Method

Each binary performs four recurrence iterations at lattice sides 8, 12, 16, 20, 22 and 24. Each case warms up and takes seven timed repeats, reporting median milliseconds. Every variant is built from the same source.

The active payload model is four arrays × 32 bytes per tile. It is a logical state/input/current/next payload, not total process memory or measured cache occupancy.

## Linux/GCC results

| Tiles/axis | Default | Loop vectoriser disabled | SLP disabled | Both disabled |
|---:|---:|---:|---:|---:|
| 8 | 0.6769 ms | 0.7017 ms | 0.6793 ms | 0.7012 ms |
| 12 | 3.4016 ms | 3.5501 ms | 3.3789 ms | 3.5290 ms |
| 16 | 10.9540 ms | 11.3464 ms | 10.8332 ms | 11.2396 ms |
| 20 | 26.1504 ms | 27.4891 ms | 26.1162 ms | 27.1237 ms |
| 22 | 38.3361 ms | 40.1280 ms | 38.1557 ms | 39.9456 ms |
| 24 | 54.8371 ms | 57.1653 ms | 55.3939 ms | 58.0992 ms |
| **Geomean default speedup** | — | **1.0427×** | **0.9983×** | **1.0396×** |

Interpretation:
- Disabling only the loop vectoriser makes this benchmark about **4.27% slower** geometrically.
- Disabling SLP alone is effectively neutral; it is about **0.17% faster** overall, within the noise expected from hosted timing.
- Disabling both vectorisers makes it about **3.96% slower** geometrically.

This points to loop vectorisation as the useful part of GCC's default vectorisation for this kernel. It does not show a meaningful SLP contribution.

The GCC report records basic-block vectorisation in selected blocks and a vectorised loop in mesh.cpp's one-time multiplication-table setup. It does not report the complete four-dimensional recurrence as one loop-vectorised region. The results therefore should not be described as wholesale SIMD execution of the entire lattice loop.

## Windows/MSVC results

The table reports MSVC /Qvec- time divided by default /O2 time. Values above 1 mean disabling the vectoriser was slower.

| Tiles/axis | /Qvec- time / default time |
|---:|---:|
| 8 | 0.9864× |
| 12 | 0.9968× |
| 16 | 0.9864× |
| 20 | 0.9551× |
| 22 | 0.9976× |
| 24 | 1.3012× |
| **Geometric mean** | **1.0312×** |

The overall geometric mean indicates a 3.12% penalty when MSVC vectorisation is disabled, but five of six individual sizes slightly favour /Qvec-. The aggregate is heavily influenced by the side-24 result, where the disabled build is about 30% slower. Treat the MSVC aggregate cautiously; the effect is strongly size-dependent and not sufficiently stable to justify a special compiler flag policy.

## Relationship to Pass62

Pass62's initial broad compiler-mode sweep showed about a 9.7% GCC improvement between its conservative and default builds. Pass63's more specific factorial isolation measures a **4.27%** effect for disabling the loop vectoriser and a near-zero effect for SLP. Use Pass63 for attributing the mechanism; treat Pass62's larger broad-sweep delta as preliminary and not a reliable estimate of the loop-vectoriser contribution.

## Decision

1. Keep normal compiler vectorisation enabled in performance builds.
2. Do not force SLP vectorisation; it showed no measurable benefit in this test.
3. Do not globally force loop unrolling.
4. Do not add platform-specific vectoriser flags based on the noisy MSVC aggregate.
5. These are hosted-runner measurements, not target i5-10400 timings.

**Decision: preserve compiler defaults.** The exact serial reference and optional Pass51 parallel path remain unchanged. A local i5-10400 run is still required before adopting any machine-specific build flags.

## Reproduction

The workflow is .github/workflows/matrixflow-pass63-vectorizer-factorial.yml. It compiles four GCC variants and two MSVC variants, runs the exactness smoke checks, and benchmarks all six lattice sizes. The Linux artifact includes the vectorisation report and default assembly listing.
