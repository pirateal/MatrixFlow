# MatrixFlow Cache Fabric — runner cache interrogation

Date: 2026-12-27  
Branch: mf-avx2-communication-unit

## Four-runner findings

The first four-worker run (Actions run [52051866903](https://github.com/pirateal/MatrixFlow/actions/runs/52051866903)) completed successfully. Linux sysfs reported these CPU0 cache entries:

| Worker | L1 data | L2 | L3 |
|---|---:|---:|---:|
| 0 | 32 KiB | 512 KiB | 32 MiB |
| 1 | 32 KiB | 512 KiB | 32 MiB |
| 2 | 32 KiB | 512 KiB | 32 MiB |
| 3 | 48 KiB | 2 MiB | 480 MiB |

The 480 MiB observation prompted a deeper topology probe.

## Full topology probe

The follow-up run (Actions run [52052014638](https://github.com/pirateal/MatrixFlow/actions/runs/52052014638)) enumerated all visible CPUs, cache IDs, sizes and shared CPU lists.

All four workers exposed four online logical CPUs (0-3).

- Three runners identified as AMD EPYC 9V74/9V74-class or EPYC 9V45-class virtualized hosts. Their visible topology reported 32 MiB unified L3 shared by CPUs 0-3, 1 MiB L2 per two-CPU pair, and 32 KiB L1 data per CPU (one runner reported 48 KiB L1 data).
- One runner identified as Intel Xeon 6975P-C. Its visible topology reported 491,520 KiB (480 MiB) unified L3 shared by CPUs 0-3, 2 MiB L2 per two-CPU pair, and 48 KiB L1 data per CPU.

The unique L3 capacities reported across these four separate runner VMs therefore total **576 MiB** (3 × 32 MiB + 480 MiB). This is aggregate cache capacity across four machines, not one directly addressable 576 MiB cache and not a guarantee that all capacity is exclusively available to our process.

The shared CPU lists are important: within each runner, its four visible vCPUs share one reported L3 instance. We must count each unique cache ID once, not add the same L3 once per CPU.

## 32 MiB working-set test

Each worker repeatedly read two 16 MiB float arrays (32 MiB total working set) for 24 passes. All workers returned identical checksums and passed the artifact aggregation check.

| Worker | Reported L3 | Time | Effective read rate |
|---|---:|---:|---:|
| 0 | 32 MiB | 23.31 ms | 34.55 GB/s |
| 1 | 32 MiB | 37.90 ms | 21.25 GB/s |
| 2 | 32 MiB | 23.78 ms | 33.87 GB/s |
| 3 | 480 MiB | 30.96 ms | 26.01 GB/s |

These are single short synthetic measurements, not stable hardware limits. The effective rate is derived from the 32 MiB of array reads per pass; it is not a measured cache-only bandwidth counter. Scheduling, host contention, CPU frequency, compiler code generation and cache residency all affect it.

In the topology follow-up, the four workers again passed. The observed effective read rates were 42.39, 26.92, 45.67 and 55.35 GB/s respectively, with the 480 MiB L3 on the Xeon runner. These short samples vary substantially and should not be used as definitive rankings.

## What this means for MatrixFlow

1. The four hosted runners expose 4 vCPUs each, not four whole physical CPU packages.
2. The runners are heterogeneous. At least one was backed by an Intel Xeon 6975P-C with a very large reported shared L3; the others exposed AMD EPYC hosts with 32 MiB shared L3.
3. A 32 MiB working set is near the entire reported L3 capacity on the AMD workers, but small relative to the Xeon runner's reported L3. It is not guaranteed to remain resident.
4. The four machines' caches cannot be pooled into one coherent cache. MatrixFlow must keep local tiles on each node and communicate selected data/results over the network.
5. The next benchmark should sweep working-set sizes (for example 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128 and 256 MiB), warm each size, pin workers where permitted, and use hardware performance counters when available. This can reveal cache-capacity transitions more reliably than a single 32 MiB point.

## Current conclusion

The user's hypothesis that the hosted CPU runners may expose substantial cache resources is supported: the observed aggregate reported L3 is 576 MiB across the four runner VMs, with one VM reporting 480 MiB. The next step is to characterize usable working-set performance and then build direct node-to-node MatrixFlow tile exchange. The cache is local to each VM; it is not remote RAM and cannot be directly addressed by another runner.