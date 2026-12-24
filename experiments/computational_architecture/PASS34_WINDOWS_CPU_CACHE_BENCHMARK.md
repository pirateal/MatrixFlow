# Pass 34 — Portable Windows CPU Cache and Packed-FP4 Benchmark

## Purpose

Provide a self-contained C++17 benchmark that the user can run on the actual Windows 10 machine. It reports the processor's visible cache topology and measures a packed four-bit-symbol bit-plane workload across working-set sizes from 16 KiB to 128 MiB.

This is a first local characterization harness, not a full implementation of the Pass33 sparse/dense lattice controller.

## What it measures

- CPU logical processor count.
- AVX2 support, including OS-enabled YMM state.
- CPUID-reported L1 data, L2 and L3 cache sizes when available.
- Four 64-bit bit planes representing 64 independent four-bit symbols per 32-byte block.
- A fixed bit-plane nonlinear mixing kernel over nine working-set sizes.
- Warmed median timing, node-updates per second, and checksum.

The kernel is deliberately scalar C++ using 64-bit operations. The compiler may optimize it for the target CPU. This gives us a portable baseline before adding explicit AVX2 variants.

## Windows build and run

Open an x64 Native Tools Command Prompt for Visual Studio (MSVC) or a terminal with MinGW-w64 GCC on PATH. Run:

```bat
run_fp4_cpu_cache_benchmark_windows.bat
```

The script compiles the C++17 program and executes it. To save output:

```bat
fp4_cpu_cache_benchmark.exe --rounds 24 --repeats 7 > pass34_results.txt
```

MSVC build: `cl /O2 /std:c++17 /EHsc fp4_cpu_cache_benchmark.cpp`

GCC build: `g++ -O3 -std=c++17 fp4_cpu_cache_benchmark.cpp -o fp4_cpu_cache_benchmark.exe`

## Reading the results

The working set is the four bit-plane arrays combined. Compare throughput as the set grows through L1/L2/L3-sized regions and beyond. Cache boundaries are not expected to appear as perfect cliffs: prefetching, associativity, other processes, memory-controller behaviour and CPU frequency all matter.

The CPUID cache sizes are hardware-reported capacities, not a promise that the benchmark owns the entire cache. Other cores and system activity share the last-level cache.

## Limitations

- The four-plane mixing function is a bit-sliced logical workload, not IEEE FP4 floating-point arithmetic and not the full weighted 4D recurrence.
- This version uses 64-bit operations; it does not yet compare scalar-byte, AVX2-byte and bit-sliced variants in the same executable.
- Timings include the kernel loop and checksum accumulation, but exclude allocation and initialization.
- No CPU frequency, power, hardware performance counter or thermal telemetry is collected.
- Results from GitHub-hosted runners are CI validation only. The target Windows machine must run the batch file to establish its own cache and throughput profile.

## Next experiment

After collecting the user's local output, add a same-process comparison of byte-per-node, AVX2 byte-per-node and 64-way bit-sliced execution, then tune tile sizes and working-set partitioning for the actual cache hierarchy.
