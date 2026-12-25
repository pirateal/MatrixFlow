# Pass62 — Compiler Code-Generation and Auto-Vectorisation Modes

## Objective

Pass62 tests whether compiler code-generation settings materially affect the same weighted 4D FP4 pointer kernel. The recurrence, row-major storage, coefficient table, and S-box are unchanged. Each executable is built from the same source and only the compiler options differ.

The GCC/Linux build modes are:

1. conservative: -O3 with tree loop-vectorisation and SLP vectorisation disabled;
2. auto: -O3 with compiler defaults for vectorisation and target ISA;
3. native: -O3 -march=native;
4. native_unroll: -O3 -march=native -funroll-loops.

The MSVC/Windows modes are:

1. msvc_default: /O2 x64;
2. msvc_avx2: /O2 /arch:AVX2.

The CI workflow retains the GCC vectorisation report, GCC assembly listings, and MSVC assembly listings so the measurements can be related to actual compiler output.

## Exactness and CI

- Each compiled binary is checked against the preferred serial Pass47/ANF result for every timed workload.
- Side-2 additionally checks against the independent decoded scalar byte oracle.
- All 36 GCC and 12 MSVC timing records report exact_match=true and retain the 120-byte Pass47 coefficient table.
- The corrected Linux/GCC and Windows/MSVC jobs both passed in [Pass62 workflow run #2](https://github.com/pirateal/MatrixFlow/actions/runs/51710567377).
- Linux host: AMD EPYC 7763, four logical processors exposed, GCC 15.2.0.
- Windows host: AMD EPYC 9V45, four logical processors exposed, MSVC 14.52.37025.

The first workflow attempt failed because the MSVC assembly-listing filename switch included an invalid colon. The /Fa option was corrected, and the successful run above uses the corrected command.

## Method

Each binary performs the same four-iteration recurrence at lattice sides 8, 12, 16, 20, 22 and 24. It warms up, then takes seven timed repeats and reports the median milliseconds. The exact output is checked outside the timed interval.

The active payload model is four arrays × 32 bytes per tile. It is a logical state/input/current/next payload, not total process memory or a measured cache-residency figure.

Speedup is conservative-build time divided by candidate time on Linux, and default-MSVC time divided by AVX2-MSVC time on Windows. Values above 1 indicate a speedup.

## Linux/GCC results

| Tiles/axis | Auto -O3 | Native -march=native | Native + loop unroll |
|---:|---:|---:|---:|
| 8 | 1.089× | 1.093× | 1.043× |
| 12 | 1.092× | 1.088× | 0.728× |
| 16 | 1.089× | 1.100× | 1.056× |
| 20 | 1.101× | 1.100× | 1.047× |
| 22 | 1.105× | 1.101× | 1.049× |
| 24 | 1.104× | 1.099× | 1.044× |
| **Geometric mean** | **1.0966×** | **1.0968×** | **0.9860×** |

Key observations:

- Enabling ordinary compiler vectorisation/SLP at -O3 improves the pointer kernel by **9.66%** geometrically over the explicitly non-vectorising build.
- Adding -march=native changes the geomean by only about **0.02 percentage points** relative to the auto build. On this host, the main benefit is not dependent on requesting the native ISA explicitly.
- Adding -funroll-loops loses about **1.40%** geometrically relative to the conservative build and about **10.1%** relative to the native build. Side 12 is particularly poor, with only 0.728× the conservative speedup.

The compiler vectorisation report identifies SLP/basic-block vectorisation at the neighbour-offset setup in the recurring tile body (the fixed eight-neighbour array) and a few supporting blocks. It also reports a vectorised loop in mesh.cpp's one-time multiplication-table initialisation. It does **not** report the complete four-dimensional recurrence loop as a single auto-vectorised loop. This distinction matters: the measured benefit is compiler-generated SIMD in selected blocks, not proof that the full lattice traversal was vectorised end-to-end.

The retained assembly listings show that the native GCC build contains AVX instructions. They are included for manual inspection rather than used to claim a specific instruction-level speedup.

## Windows/MSVC results

| Tiles/axis | /arch:AVX2 speedup over /O2 |
|---:|---:|
| 8 | 1.007× |
| 12 | 1.013× |
| 16 | 1.012× |
| 20 | 0.998× |
| 22 | 1.019× |
| 24 | 0.993× |
| **Geometric mean** | **1.0071×** |

MSVC's explicit AVX2 build is about **0.71% faster** geometrically. It improves several sizes but is slightly slower at sides 20 and 24. The AVX2 assembly listing contains YMM/VEX instructions; the default x64 listing is predominantly XMM/SSE code. The small timing change shows that the existence of AVX2 instructions alone does not guarantee a large improvement for this workload.

## Interpretation and decision

1. The largest robust result is that disabling compiler vectorisation costs roughly 9.7% on this GCC build.
2. -march=native adds almost nothing beyond GCC's ordinary -O3 auto settings in this runner.
3. Forced loop unrolling is harmful overall and has a severe side-12 regression.
4. MSVC /arch:AVX2 yields only a sub-1% overall gain on this host.
5. These are hosted-runner measurements, not measurements on the user's i5-10400. No production dispatch or compiler default is changed by this experiment.

**Decision: retain normal compiler vectorisation in performance builds and do not globally force loop unrolling.** The explicitly non-vectorising flags remain useful for controlled microbenchmarks, but should not be mistaken for the fastest general build mode. Keep the existing serial reference and optional Pass51 worker path unchanged until the target i5-10400 is measured.

## Reproduction

Run run_fp4_weighted_4d_codegen_modes_windows.bat from this directory. With MSVC it builds default x64 and AVX2 variants and captures assembly listings. With MinGW GCC it builds conservative, auto, native and native-unrolled variants and captures vectorisation/assembly diagnostics. It then runs exactness checks and benchmarks all six lattice sizes.
