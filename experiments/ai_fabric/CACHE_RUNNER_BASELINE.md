# Cache topology and working-set probe — initial runner results

Run [53086384111](https://github.com/pirateal/MatrixFlow/actions/runs/53086384111), commit `98568cbd45b669293a8884ec4bee5bd03ac8cb01`. Both Ubuntu x86-64 and ARM64 jobs completed successfully and uploaded topology and scan artifacts.

## Runner topology observed

| Property | x86-64 | ARM64 |
|---|---:|---:|
| CPU model | Intel Xeon Platinum 8573C | Arm Neoverse-N2 |
| Visible logical CPUs | 4 | 4 |
| L1 data | 48 KiB/core | 64 KiB/core |
| L2 | 2 MiB/core | 1 MiB/core |
| Shared L3 | 260 MiB | 128 MiB |
| ISA | AVX2, AVX-512, VNNI, GFNI, VAES | NEON, SVE, SVE2, i8mm |

These are guest-visible cache capacities, not a guarantee that the full physical host cache is dedicated to the job. Nevertheless, these are substantial shared L3 capacities for four visible CPUs and justify explicit cache-resident workload experiments.

## Initial sequential scan (diagnostic only)

| Working set | x86-64 GB/s | ARM64 GB/s |
|---:|---:|---:|
| 16 KiB | 149.7 | 61.7 |
| 64 KiB | 111.2 | 61.0 |
| 256 KiB | 110.7 | 48.5 |
| 1 MiB | 107.7 | 43.0 |
| 4 MiB | 29.4 | 47.3 |
| 16 MiB | 28.9 | 46.7 |
| 64 MiB | 28.1 | 34.0 |
| 128 MiB | 18.6 | 22.2 |
| 256 MiB | 16.1 | 21.1 |

The first probe produced zero aggregate checksums because it XORed identical scans an even number of times, and it lacked a compiler memory barrier between repeated reads. The values are therefore diagnostic only, not accepted bandwidth figures. The next revision adds a compiler barrier between repetitions and uses additive aggregation so the scan result remains observable.

## Follow-up measurements

The probe also reports dependent pointer-chase latency, intentionally separate from streaming bandwidth. Next compare single-core and all-core scans, and use cache topology to size inference batches and tiles. This distinguishes cache bandwidth from dependent-load latency and avoids assuming a large L3 automatically benefits every decode workload.
