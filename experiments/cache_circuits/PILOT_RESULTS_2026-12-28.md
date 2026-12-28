# Cache circuit pilot — 2026-12-28

## Run identity

- Repository: `pirateal/MatrixFlow`
- Branch: `matrixflow-three-architecture-lab`
- Workflow: `MatrixFlow Cache Circuit Fabric Pilot`
- Run: [52251799772](https://github.com/pirateal/MatrixFlow/actions/runs/52251799772)
- Result: **workflow passed; circuit correctness checks passed**
- Artifact: `matrixflow-cache-circuit-pilot-52251799772` (runner inventory, JSON measurements, cache sweep)

## Runner discovered

- Guest CPU: AMD EPYC 9V74 80-Core Processor
- Guest-visible allocation: 4 logical CPUs, 2 cores / 2 threads per core
- Hypervisor: Microsoft / Hyper-V full virtualization
- L1 data: 32 KiB per reported instance (2 instances)
- L1 instruction: 32 KiB per reported instance (2 instances)
- L2 unified: 1 MiB per reported instance (2 instances)
- L3 unified: 32 MiB (1 instance)

This is a guest-visible hardware report, not proof that the physical host's cache topology or allocation is exclusively assigned to this job.

## Circuit results

All three MatrixFlow lookup-table paths produced exactly matching checksums against scalar references.

| Circuit | MatrixFlow LUT throughput | Scalar throughput | LUT result |
|---|---:|---:|---:|
| FP4 ALU | 1.817 billion ops/s | 14.124 billion ops/s | 7.77× slower |
| RGB → YUV video transform | 0.823 billion ops/s | 10.695 billion ops/s | 13.0× slower |
| 8-tap audio FIR | 1.135 billion ops/s | 19.103 billion ops/s | 16.8× slower |

The process CPU time was almost equal to elapsed wall time in all six measurements. That is consistent with a single CPU-bound process continuously executing the kernels. It is not evidence of CPU-independent cache execution.

These first LUT paths are intentionally simple software circuit representations. They are not yet the optimized bit-sliced MatrixFlow fabric, and their slower results show that table lookups alone are not a useful accelerator. The next implementation must exploit MatrixFlow's parallel bit-plane / vector logic and reduce dependent loads.

## Cache working-set sweep

The dependent-load latency measurements were:

| Working set | Median ns/load |
|---:|---:|
| 4 KiB | 1.387 |
| 8 KiB | 1.416 |
| 16 KiB | 1.354 |
| 32 KiB | 1.421 |
| 64 KiB | 3.071 |
| 128 KiB | 3.596 |
| 256 KiB | 3.889 |
| 512 KiB | 5.424 |
| 1 MiB | 7.309 |
| 2 MiB | 11.259 |
| 4 MiB | 14.292 |
| 8 MiB | 16.727 |
| 16 MiB | 86.020 |

The sharp 16 MiB increase is anomalous relative to the reported 32 MiB L3 and should be repeated. VM effects, translation lookaside buffer pressure, host contention and cache partitioning can affect guest-visible measurements. Do not infer exact cache residency from this sweep alone.

## Conclusions

1. **The runner acquisition worked.** We obtained a 4-vCPU AMD EPYC-backed GitHub-hosted VM with a reported 32 MiB L3 cache.
2. **Circuit correctness worked.** FP4 ALU, video transform and audio FIR outputs matched their scalar references.
3. **The simple LUT architecture did not accelerate these workloads.** It was slower than compiler-optimized scalar code.
4. **The no-CPU-cycle hypothesis is not supported.** Software kernels consumed CPU time approximately equal to wall time. A cache-resident data structure does not autonomously execute; the CPU still performs loads, arithmetic and control.
5. **Physical cache residency remains unproven.** The cache sweep is a latency profile, not a hardware residency trace.

## Next stage — do not scale up yet

Keep the next run short and focused:

- Replace the naive LUT kernels with the existing MatrixFlow bit-sliced / FP4 fabric and recurrent ALU-register representation.
- Compare scalar, compiler-vectorized, MatrixFlow bit-sliced and LUT implementations using identical input data and checksums.
- Pin to one CPU where possible; warm up; run multiple independent repetitions.
- Add optional Linux `perf stat` counters for cycles, instructions, cache references and cache misses. Treat permission-denied counters as unavailable, not zero.
- Sweep circuit state sizes around this runner's reported L1/L2/L3 boundaries, including a 16–64 MiB LLC sweep.
- Add streaming measures: video frames/s and frame latency; audio samples/s, real-time factor and underruns.
- Add a background cache-thrash competitor to test whether the circuit degrades when LLC is contested.
- Only after a clear win, scale to another runner family or multiple workers.

A future hardware implementation that truly removes CPU execution would require a programmable execution engine or physical logic fabric; ordinary CPU cache is storage, not an independent FPGA fabric.
