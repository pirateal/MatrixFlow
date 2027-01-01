# NakEngine Hyper Cloud Vulkan Pilot

Small headless C++20 build and CPU simulation benchmark for MatrixFlow's hybrid runner pool.

## What this checks
- CMake + C++20 on Ubuntu x86_64 and ARM64.
- Vulkan loader/headers and GLFW development integration compile and link.
- A deterministic particle-style simulation executes on each architecture.
- Each runner uploads a JSON benchmark artifact.

## Limits
GitHub-hosted runners are headless CPU build/benchmark workers. This does not claim remote Vulkan GPU rendering, a running desktop window, or low-latency frame streaming. The player workstation remains the renderer; cloud workers are suited to builds, asset processing, world generation, and background simulation.

## Benchmark
400,000 bodies x 160 steps per runner (64 million body updates). Results are separate architecture measurements, not a shared-memory parallel speedup.

## Initial live runner results (2027-01-01)

Two successful runs completed on separate Ubuntu 24.04 hosted workers:

| Run | Runner | Body updates | Time | Throughput | Checksum |
|---|---|---:|---:|---:|---:|
| 53132887610 | x86_64 | 64,000,000 | 2.157 s | 29.67 M/s | 737.854423 |
| 53132887610 | ARM64 | 64,000,000 | 2.130 s | 30.04 M/s | 737.854423 |
| 53133026850 | x86_64 | 64,000,000 | 2.582 s | 24.79 M/s | 737.854423 |
| 53133026850 | ARM64 | 64,000,000 | 2.131 s | 30.03 M/s | 737.854423 |

Both architectures configured, compiled, linked Vulkan 1.3 + GLFW 3.3.10, passed the smoke test, and uploaded artifacts. The identical checksum across all measurements confirms matching simulation output. The x86 timing varied by about 16% between runs, so these are early hosted-runner observations rather than a controlled CPU ranking. The ARM measurements were stable across the two runs.

Run links:
- https://github.com/pirateal/MatrixFlow/actions/runs/53132887610
- https://github.com/pirateal/MatrixFlow/actions/runs/53133026850

This proves cross-architecture cloud build and CPU simulation execution. It does **not** yet prove cross-runner live task routing, GPU rendering, or a distributed speedup. Those are the next integration tests.
