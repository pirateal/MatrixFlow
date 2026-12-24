# Pass 34 — Portable Windows CPU Cache and Packed-FP4 Benchmark

## Purpose

Provide a self-contained C++17 benchmark that can run on the actual Windows 10 machine. It reports processor cache topology and measures a packed four-plane FP4-style workload across working-set sizes from 16 KiB to 128 MiB.

This is a first local characterization harness, not a full implementation of the Pass33 sparse/dense lattice controller.

## What it measures

- CPU logical processor count.
- AVX2 support, including OS-enabled YMM state.
- L1 data, L2 and L3 cache sizes, using CPUID with Windows API or Linux sysfs fallback.
- Four 64-bit bit planes representing 64 independent four-bit symbols per 32-byte block.
- A fixed bit-plane nonlinear mixing kernel over nine working-set sizes.
- Warmed median timing, node-updates per second, and checksum.

The kernel is deliberately expressed using portable 64-bit C++ operations. The compiler may optimize it for the target CPU. This gives us a portable baseline before adding explicit AVX2 variants.

## CI validation

GitHub Actions run [51585592796](https://github.com/actions/runs/51585592796) completed successfully: all 73 workflow steps passed. The Pass34 smoke test compiled and exercised all nine working sets, and verified that cache topology was successfully discovered.

The hosted runner reported:
- 16 logical processors
- AVX2 enabled
- L1 data cache: 32 KiB
- L2 cache: 1 MiB
- L3 cache: 32 MiB

These are the runner's properties, not the user's i5-10400. The hosted runner is a validation environment only.

## Example CI sweep

The latest run measured the following median rates. The machine and run differ from the first Pass34 run, so these numbers are an example of the harness output, not a cross-run comparison.

| Working set | Logical FP4 nodes | Median time | Node updates/s |
|---:|---:|---:|---:|
| 16 KiB | 32,768 | 0.0043 ms | 182.2 billion |
| 32 KiB | 65,536 | 0.0101 ms | 156.0 billion |
| 64 KiB | 131,072 | 0.0214 ms | 147.1 billion |
| 256 KiB | 524,288 | 0.0924 ms | 136.2 billion |
| 1 MiB | 2,097,152 | 0.3977 ms | 126.6 billion |
| 4 MiB | 8,388,608 | 1.6248 ms | 123.9 billion |
| 16 MiB | 33,554,432 | 6.8485 ms | 117.6 billion |
| 64 MiB | 134,217,728 | 46.2221 ms | 69.7 billion |
| 128 MiB | 268,435,456 | 218.2947 ms | 29.5 billion |

The fall in throughput at large working sets is consistent with memory-hierarchy effects, but this benchmark alone does not isolate cache misses or prove a particular cache boundary. Hardware performance counters and controlled repeated runs are needed for that.

## Windows build and run

Open an x64 Native Tools Command Prompt for Visual Studio (MSVC) or a terminal with MinGW-w64 GCC on PATH. Run:

```bat
run_fp4_cpu_cache_benchmark_windows.bat
```

To save output:

```bat
fp4_cpu_cache_benchmark.exe --rounds 24 --repeats 7 > pass34_results.txt
```

MSVC build: `cl /O2 /std:c++17 /EHsc fp4_cpu_cache_benchmark.cpp`

GCC build: `g++ -O3 -std=c++17 fp4_cpu_cache_benchmark.cpp -o fp4_cpu_cache_benchmark.exe`

## Reading the results

The working set is the combined size of the four bit-plane arrays. Compare throughput as the set grows through L1/L2/L3-sized regions and beyond. Cache boundaries are not expected to appear as perfect cliffs: prefetching, associativity, other processes, memory-controller behaviour and CPU frequency all matter.

The reported cache sizes are hardware/OS-reported capacities, not a promise that the benchmark owns the entire cache. Other cores and system activity share the last-level cache.

## Limitations

- The four-plane mixing function is a bit-sliced logical workload, not IEEE FP4 floating-point arithmetic and not the full weighted 4D recurrence.
- This version uses 64-bit operations; it does not yet compare scalar-byte, AVX2-byte and bit-sliced variants in the same executable.
- Timings include the kernel loop and checksum accumulation, but exclude allocation and initialization.
- No CPU frequency, power, hardware performance counter or thermal telemetry is collected.
- GitHub-hosted runner results do not predict the target Windows machine's performance. Run the batch file locally to establish its own cache and throughput profile.

## Next experiment

After collecting local output, add a same-process comparison of byte-per-node, AVX2 byte-per-node and 64-way bit-sliced execution, then tune tile sizes and working-set partitioning for the actual cache hierarchy.
