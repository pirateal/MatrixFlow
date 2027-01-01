# NakEngine Hypercloud Benchmarks

All experiments are isolated on `nakengine-hypercloud-vulkan-pilot`; `main` is untouched.

## Distributed simulation scaling — run 53133292914

**Result: PASS.** The existing MatrixFlow authenticated worker fabric was used for a real multi-runner simulation test. Eight Ubuntu 24.04 GitHub-hosted workers joined one controller over the authenticated reverse-link/Mux transport, with a temporary Cloudflare Quick Tunnel for rendezvous. The controller assigned tasks through the existing SQLite-backed HardwarePool scheduler.

### Workload and verification

- Mandelbrot procedural simulation/render workload: 512 × 512 pixels.
- 64 tiles, each 64 × 64 pixels.
- Maximum 80 iterations per pixel.
- Identical workload repeated at 1, 2, 4 and 8 active workers.
- Worker-affinity scheduling was tested, followed by unconstrained scheduling.
- Every tile's pixel count and SHA-256 digest was checked against the controller's independently calculated expected result.
- All 8 workers registered; no affinity fallbacks; every stage passed.

This is a distributed CPU workload benchmark using the MatrixFlow runtime, not yet a benchmark of NakEngine's C++ Vulkan renderer. The Vulkan compile/link pilot is recorded separately below.

### Results

| Active workers | Worker mix | Tiles | Pixels | Wall time | Throughput | Speedup vs 1 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 1 x86_64 | 64 | 262,144 | 16.849 s | 15,558 px/s | 1.00× |
| 2 | 2 x86_64 | 64 | 262,144 | 8.731 s | 30,025 px/s | 1.93× |
| 4 | 4 x86_64 | 64 | 262,144 | 4.345 s | 60,333 px/s | 3.88× |
| 8 | 4 x86_64 + 4 ARM64 | 64 | 262,144 | 2.744 s | 95,544 px/s | 6.14× |
| 8, unpinned | 4 x86_64 + 4 ARM64 | 64 | 262,144 | 2.386 s | 109,859 px/s | 7.06× |

Eight-worker affinity efficiency relative to ideal linear scaling: **76.8%**. The unpinned scheduler improved throughput by approximately **15.0%** over the affinity-pinned eight-worker stage on this run.

### Task distribution

- 1 worker: 64 tiles.
- 2 workers: 32 tiles each.
- 4 workers: 16 tiles each.
- 8 workers: 8 tiles each.
- Unpinned 8-worker stage: worker distribution 6, 6, 15, 6, 7, 8, 9, 7 tiles.

### Interpretation

The measured workload scaled strongly as workers were added. The 8-worker result is a mixed-architecture result, while the 1/2/4-worker stages use the first one, two and four x86_64 workers respectively. Therefore this is a practical scale-out measurement, not a clean per-architecture comparison. The controller, task submission, remote transport, polling and result verification are included in stage wall time; the measurement is end-to-end scheduler throughput, not raw CPU kernel throughput.

Run: https://github.com/pirateal/MatrixFlow/actions/runs/53133292914

## C++20 / Vulkan toolchain pilot

Runs **53132887610**, **53133026850** and **53133125507** passed on both Ubuntu x86_64 and ARM64. The project configured and linked Vulkan 1.3 and GLFW 3.3.10, passed the smoke test, and executed a deterministic 400,000-body × 160-step CPU simulation (64 million body updates) on each architecture.

First run:
- x86_64: 2.157 s, 29.67 million body updates/s.
- ARM64: 2.130 s, 30.04 million body updates/s.

Repeat run:
- x86_64: 2.582 s, 24.79 million body updates/s.
- ARM64: 2.131 s, 30.03 million body updates/s.

All reported checksums matched (737.854423). These hosted-runner timings are noisy and should be treated as preliminary.

## Next benchmark

Repeat the distributed 1/2/4/8-worker run to measure run-to-run variance. Then increase image size and tile count to reduce fixed orchestration overhead and test longer sustained throughput. After that, integrate a C++ simulation kernel into the same worker protocol so we can compare the Python reference workload with native NakEngine code. Keep rendering on the local GPU; do not interpret headless cloud Vulkan library availability as remote GPU rendering.
