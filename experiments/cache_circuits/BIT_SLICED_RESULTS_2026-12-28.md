# MatrixFlow bit-sliced cache benchmark — first results

Date: 2026-12-28
Repository: `pirateal/MatrixFlow`
Branch: `matrixflow-three-architecture-lab`
Workflow: [MatrixFlow Bit-Sliced Cache Fabric Benchmark](https://github.com/pirateal/MatrixFlow/actions/runs/52252027518)

## Status

**Workflow passed.** Exhaustive correctness passed for scalar, AVX2 and AVX-512 backends. All 65,536 packed-byte input pairs per backend and 17 tail/random lengths passed for both arithmetic operators.

## Runner

- AMD EPYC 9V74 80-Core Processor (guest-visible)
- 4 logical CPUs, 2 cores / 2 threads per core
- Hyper-V full virtualisation
- L1D: 32 KiB per core (2 instances)
- L1I: 32 KiB per core (2 instances)
- L2: 1 MiB per core (2 instances)
- L3: 32 MiB shared (1 instance)
- AVX2 and AVX-512F/BW were exposed and runtime-selected.
- This remains a virtual machine; physical host topology and exclusive cache allocation are not established.

## Best measured results

### Packed base-16 two-digit addition

For a 4 KiB input/output array profile (three arrays, 12 KiB total working set):

| Backend | Logical output throughput |
|---|---:|
| Scalar | 0.769 GB/s |
| AVX2 | 28.746 GB/s |
| AVX-512 | 33.138 GB/s |

AVX-512 measured approximately **43.1×** scalar throughput. At 16 KiB per array (48 KiB total), AVX-512 measured 31.216 GB/s. At 4 MiB per array (12 MiB total), it measured 16.834 GB/s. At 16 MiB per array (48 MiB total, larger than the reported 32 MiB L3), it measured 11.558 GB/s.

### Independent FP4 lane additions

For a 4 KiB per-array profile (four arrays, 16 KiB total):

| Backend | Logical FP4 lane additions/s |
|---|---:|
| Scalar | 1.100 billion |
| AVX2 | 44.650 billion |
| AVX-512 | 50.367 billion |

AVX-512 measured approximately **45.8×** scalar throughput. At 16 KiB per array (64 KiB total), AVX-512 measured 51.393 billion lane additions/s. At 1 MiB per array (4 MiB total), it measured 41.424 billion/s. At 16 MiB per array (64 MiB total), it measured 17.698 billion/s.

These are logical operation-rate figures from short, three-repeat benchmarks. They are not DRAM bandwidth, sustained production throughput, or proof of cache residency. The smallest profile's timings are very short, so repeat with longer timed batches and more samples before treating the exact ratios as stable.

## Hardware counters

The workflow attempted `perf stat` for cycles, instructions, cache references and misses. The hosted runner denied access (`perf_event_paranoid=4`, no CAP_PERFMON/CAP_SYS_ADMIN). The counters are **unavailable**, not zero. CPU-cycle and cache-miss attribution therefore remains open.

## What this says about the hypothesis

1. The established MatrixFlow packed-FP4 SIMD implementation is dramatically faster than its scalar reference on this runner.
2. The prior naive lookup-table circuit was the wrong implementation for this workload. Bit-sliced vector arithmetic is the promising direction.
3. AVX-512 is doing conventional CPU SIMD execution. This is evidence for highly parallel CPU-executed MatrixFlow logic, not an autonomous circuit in cache and not zero CPU cycles.
4. The sharp throughput drop as the total working set grows from a few KiB to tens of MiB is consistent with a memory-hierarchy effect, but it does not independently identify cache residency.

## Next experiment

- Increase each timed run to at least 100–250 ms and collect 9–15 samples; report median and spread.
- Use CPU affinity where available and record effective CPU frequency/governor information.
- Add a cache-thrash competitor and repeat the same arithmetic workload.
- Build a fused streaming circuit that combines multiple FP4 operations without intermediate array round-trips.
- Then use the same fused kernel in a video pixel pipeline and audio DSP path.
- Seek a runner/environment where PMU counters are permitted, or use another validated measurement method.

## Interpretation boundary

CPU cache is clocked SRAM and a cache-resident software kernel still requires the CPU to issue instructions. A true no-CPU-cycle execution engine would require physical programmable logic or a dedicated execution unit. This benchmark measures how efficiently MatrixFlow's logic maps onto existing CPU vector hardware and its memory hierarchy.
