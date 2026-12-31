# S60 Phase 8 — Architecture Track Results

Date: 2026-12-31  
Branch: `matrixflow-babylonian-s60-v1`  
Workflow run: [52919764703](https://github.com/pirateal/MatrixFlow/actions/runs/52919764703)  
Tested commit: `a3e3e9354e84237daf92fd2467f075b646cca775`

## Run status

All four jobs passed:

- Ubuntu x86-64 shared S60 suite
- Ubuntu ARM64 shared S60 suite
- x86-64 cache-tile sweep
- ARM64 extended long-chain profile

All arithmetic comparisons in these jobs reported correctness passed. The workflow uploaded four raw-result artifacts; the architecture-track artifacts are:

- x86-64 cache track: artifact ID `18310927171`
- ARM64 long-chain track: artifact ID `18311890001`

## x86-64 cache-tile track

Runner topology observed in the artifact:

- CPU: AMD EPYC 9V45 96-Core Processor (virtualized runner allocation)
- Visible CPUs: 4
- L1 data: 48 KiB per core
- L2: 1 MiB per core
- L3: 32 MiB shared
- Cache line: 64 bytes

The sweep compared full-array stage passes with tiled stage execution. Timing includes final output-buffer normalization. All 36 comparisons passed independent correctness checks.

| Array size | Stages | Best tile | Full/tiled speed ratio |
|---:|---:|---:|---:|
| 256 KiB | 2 | 16,384 | 1.137x |
| 256 KiB | 8 | 4,096 | 1.036x |
| 256 KiB | 32 | 4,096 | 1.016x |
| 1 MiB | 2 | 1,024 | 1.153x |
| 1 MiB | 8 | 4,096 | 1.037x |
| 1 MiB | 32 | 4,096 | 1.008x |
| 4 MiB | 2 | 4,096 | 1.162x |
| 4 MiB | 8 | 16,384 | 1.044x |
| 4 MiB | 32 | 16,384 | 1.022x |
| 16 MiB | 2 | 1,024 | 1.149x |
| 16 MiB | 8 | 4,096 | 1.043x |
| 16 MiB | 32 | 4,096 | 1.012x |

Interpretation: cache tiling produced a modest but repeatable-looking improvement within this single allocation, strongest for two-stage execution (about 1.10–1.16x). For 32-stage chains, the gain was close to noise-level (about 1.01–1.02x). Tile winners did not map to one universal tile size, and should not be promoted to defaults from this single run.

The shared x86 suite also reported that the native six-plane kernel did not win at small working sets; the 64 MiB MCCE case was 1.2365x faster than flat scalar, while smaller cases were slower. This reinforces that x86 and ARM should retain independent kernel profiles.

## ARM64 long-chain track

Runner topology:

- CPU: Arm Neoverse-N2
- Visible CPUs: 4
- L1 data: 256 KiB total (4 instances)
- L2: 4 MiB total (4 instances)
- L3: 128 MiB shared

The long-chain profile includes input and output conversion in the native six-plane path. All six cases passed correctness:

| Array size | Stages | Scalar ns/digit | Native end-to-end ns/digit | Speedup |
|---:|---:|---:|---:|---:|
| 256 KiB | 128 | 59.9434 | 36.3935 | 1.65x |
| 256 KiB | 256 | 119.9403 | 65.5412 | 1.83x |
| 256 KiB | 512 | 239.0694 | 123.7641 | 1.93x |
| 1 MiB | 128 | 59.9546 | 37.0337 | 1.62x |
| 1 MiB | 256 | 119.1210 | 66.7733 | 1.78x |
| 1 MiB | 512 | 239.5516 | 126.1988 | 1.90x |

The shared ARM MCCE suite also reported native-plane speedups of approximately 5.29–5.55x over flat scalar across 256 KiB to 64 MiB. These are separate measurements from the long-chain end-to-end pipeline and should not be conflated.

## Conclusions and next validation

1. Keep x86-64 and ARM64 as separate optimization tracks.
2. ARM64 six-plane execution is promising for long dependent chains: 1.62–1.93x end-to-end in this allocation.
3. x86 cache tiling is a smaller optimization (about 1–16%); test additional tile sizes and fresh allocations before selecting defaults.
4. Do not generalize these results across all CPUs from one runner allocation.
5. Repeat both architecture-specific jobs on fresh allocations and compare CPU/cache topology before considering heterogeneous routing.
6. Continue to include conversion, correctness, and output normalization in end-to-end comparisons. Preserve compute-only numbers as a separate category.

No changes were made to `main`.

## Fresh-allocation repeat — run 52920578603

Repeat commit: `8fd29f23f01f095512ce381150b648245cda39f9`.

Both architecture-specific jobs passed again on a fresh allocation. The shared x86-64 and ARM64 suites also passed, including all correctness validators and raw artifact uploads.

### ARM64 long-chain repeat

The second ARM64 allocation reproduced the first run closely. Conversion is included in the native end-to-end path.

| Array size | Stages | Scalar ns/digit | Native end-to-end ns/digit | Speedup |
|---:|---:|---:|---:|---:|
| 256 KiB | 128 | 59.9148 | 36.6810 | 1.63x |
| 256 KiB | 256 | 119.4594 | 66.0681 | 1.81x |
| 256 KiB | 512 | 238.4960 | 124.6374 | 1.91x |
| 1 MiB | 128 | 59.6998 | 36.8799 | 1.62x |
| 1 MiB | 256 | 119.3218 | 66.5432 | 1.79x |
| 1 MiB | 512 | 238.1516 | 125.4593 | 1.90x |

This is a second successful allocation with a very similar speedup curve. It strengthens the case for an ARM64 long-chain specialization, but is not evidence that every ARM64 CPU will behave identically.

### x86-64 cache-tile repeat

All 36 comparisons passed. Best full-array/tiled ratios for each working set were:

| Array size | Best tile | Stages | Full/tiled ratio |
|---:|---:|---:|---:|
| 256 KiB | 16,384 | 32 | 1.010x |
| 1 MiB | 4,096 | 8 | 1.045x |
| 4 MiB | 4,096 | 2 | 1.061x |
| 16 MiB | 4,096 | 2 | 1.081x |

At 256 KiB, two-stage tiling was slower for every tile tested. The earlier allocation reached a larger peak, so the repeat supports only a modest, size- and stage-dependent tiling benefit. Do not fix a universal tile size from these results.

### Shared-suite architecture contrast

The shared ARM64 MCCE run detected 64 KiB L1, 1 MiB L2 and 128 MiB L3. Its resident native-plane kernel measured 5.37–5.50x the flat-scalar throughput across 256 KiB–64 MiB. This is compute-only with the data already in native planes; it is not an end-to-end conversion-inclusive speedup.

The shared x86-64 MCCE run detected 32 KiB L1, 1 MiB L2 and 32 MiB L3. Native planes were slower than flat scalar for 256 KiB–16 MiB, but measured 1.31x faster at 64 MiB. This again argues for architecture- and working-set-specific choices rather than a global default.

The standalone FP4 bridge, which transposes byte arrays into and out of planes for each operation, was much slower than scalar arithmetic on both architectures. This confirms that repeated conversion is expensive. The long-chain ARM result depends on retaining the plane representation across many stages.

Carry lookup and packed-six arithmetic also remained slower than their byte/division baselines in the repeated shared suite. Packed-six still reduced operand storage by 25%, so it remains a storage/transport option rather than a scalar-compute default.

## Updated decision

1. ARM64 persistent six-plane chains are the strongest validated S60 optimization so far: two fresh allocations both measured about 1.62–1.63x at 128 stages and 1.90–1.93x at 512 stages, end-to-end.
2. x86-64 cache tiling offers modest gains on larger working sets, but tile selection and gain vary by allocation.
3. x86-64 native planes are not generally faster in the tested MCCE sizes; the 64 MiB case is a promising exception requiring another repeat.
4. The per-operation FP4 transpose path is not a performance strategy. Preserve and reuse native planes across a chain.
5. Keep the x86 and ARM kernels independently selected. Do not route work heterogeneously until local kernel profiles and transfer costs are measured.

