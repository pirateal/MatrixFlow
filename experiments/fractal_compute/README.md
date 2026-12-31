# MatrixFlow CPU Distributed Fractal Engine

This experiment renders a Mandelbrot set using ordinary CPU workers only. It does not use CUDA, a GPU, or a GPU-backed library.

## Execution model

- The image is divided into deterministic 64x64 tiles.
- Tile IDs are assigned cyclically by tile_id modulo worker_count.
- Eight independent x86-64 and ARM64 GitHub Actions runners compile the same C11/OpenMP kernel and calculate their assigned tiles.
- OpenMP dynamically schedules each runner's local tile queue across its CPU threads.
- Each worker emits a sparse full-frame uint16 iteration buffer and timing metadata.
- A separate serial CPU run creates the reference frame.
- The assembler reconstructs the distributed frame and requires byte-for-byte equality with the serial reference before publishing the PNG and report.

This is a distributed batch-rendering demonstration using independent GitHub-hosted CPU runners and artifact exchange. It is not yet a persistent peer-to-peer live cluster; it isolates compute correctness and scaling from network-fabric overhead.

## Default demonstration

- 3,840 x 2,160 pixels (8,294,400 pixels)
- 768 maximum iterations
- 64 x 64 tiles
- Eight distributed workers: four Ubuntu x86-64 and four Ubuntu ARM64
- One serial CPU reference run
- Four OpenMP threads per worker

## Metrics and correctness

The final report includes per-worker architecture, CPU count, tiles, pixels, compute time, serial time, distributed compute-stage time, throughput, speedup estimate and SHA-256 hashes. The assembler refuses to publish a result if any distributed pixel differs from the serial reference.

The speedup is a compute-stage comparison: serial compute time divided by the slowest worker compute time. It excludes GitHub queue time, checkout, compilation and artifact transfer. It is not end-to-end cluster speedup.

## Current limits

- Uses binary64 Mandelbrot arithmetic and 16-bit iteration counts.
- Requires little-endian CPUs for the raw interchange format; the targeted x86-64 and ARM64 Linux runners satisfy this.
- Uses static cyclic tile ownership; work is not yet migrated between machines.
- This is a CPU compute benchmark, not an FP4 arithmetic benchmark. FP4 integration is a later experiment.
