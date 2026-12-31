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
