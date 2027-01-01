# MatrixFlow Hypercloud CPU fractal generation

**Direction:** CPU-only. Use ordinary GitHub-hosted Ubuntu x86-64 and ARM64
runners through the existing MatrixFlow HardwarePool. No GPUs, CUDA, Stable
Diffusion, model weights, or external AI inference services are required.

## First distributed image benchmark

The current implementation renders a mathematically defined Mandelbrot set
using the existing authenticated HardwarePool, SQLite task leases, pinned-TLS
reverse-link MuxTunnel, and eight-worker pool (four x86-64 and four ARM64).

- Default workflow output: 4096 × 2304 RGB PNG (4K UHD).
- Tile size: 128 × 128 pixels; 576 independent tiles at this resolution.
- Default iteration limit: 180.
- Workers return bounded base64-encoded iteration-count tiles.
- The controller independently recomputes every tile before accepting it.
- The controller assembles and colourizes the verified tiles into one PNG.
- The campaign requires all eight workers to contribute at least one tile.
- The pool returns to four active and four standby workers after rendering.

This is deterministic CPU computation, not AI-generated imagery. It provides
a reproducible workload for measuring throughput, worker balance, scheduling,
verification overhead, network transfer and scaling across x86-64 and ARM64.

## Next renderer upgrades

The current renderer is a first baseline. Improve image quality while keeping
the same tile protocol and CPU execution path:

1. Smooth escape-time values and a continuous colour palette, instead of one
   integer iteration count per pixel.
2. Julia-set rendering and configurable complex-plane view bounds.
3. Deep-zoom precision escalation when IEEE double precision cannot resolve
   adjacent pixels reliably.
4. Multi-pass rendering: low-resolution preview followed by full-detail tiles.
5. A browser viewer with pan/zoom and progressive tile replacement. A viewport
   change should request only newly visible tiles, not rerender the whole image.
6. 8K and larger offline renders, reporting time, pixel/iteration throughput,
   worker contribution, dimensions and SHA-256.

The live viewer must use the existing Hypercloud controller and task lease
path, not a second worker registry or parallel transport.

## Run the 4K distributed fractal campaign

Workflow:
`.github/workflows/matrixflow-hypercloud-fractal-image.yml`

It provisions one controller and eight Ubuntu workers (four x86-64 and four
ARM64). Default inputs produce a 4096 × 2304 image with 180 iterations. The
artifact contains the assembled PNG, a JSON report with verification and
worker distribution, and controller/tunnel logs.

The workflow uses an ephemeral Cloudflare Quick Tunnel for rendezvous with
the existing authenticated reverse-link MuxTunnel.

## Qualification

```bash
PYTHONPATH=experiments/hardware_pool:experiments/network_node \
  python -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v
```

A successful preflight proves local tile and HardwarePool regression tests
pass. It does not prove the remote eight-worker image job completed. Only
claim campaign success after inspecting the PNG artifact and confirming the
report shows all tiles independently verified and all eight workers used.
