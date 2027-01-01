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
