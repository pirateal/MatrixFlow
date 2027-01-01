# MatrixFlow Vector Fabric (MVF)

CPU-only experimental rendering engine, isolated from existing MatrixFlow runtime paths.

## Initial benchmark

- Direct 1T: primitive structures and the common raster kernel on one CPU thread.
- Direct MT: same structures/kernel, parallelized over disjoint horizontal framebuffer bands.
- Vector decode MT: fixed-width 24-byte vector commands are decoded, then use the exact same raster kernel and row-band scheduler.

Every path renders the same deterministic rectangle/ellipse scene. Checksums must match. The benchmark reports median time after a warm-up, command bytes, and equivalent raw RGBA frame bytes.

This first test intentionally measures command representation and decode overhead; it does not claim vector commands are faster. Later stages will add path transforms, clipping, tile binning, incremental updates and real swarm transport, with each cost measured separately.

## Build

Requires C++17 and the standard library only. No GPU, CUDA or graphics API.

\`\`\`sh
g++ -O3 -DNDEBUG -std=c++17 -pthread experiments/vector_fabric/vector_fabric.cpp -o vector_fabric
./vector_fabric --quick
./vector_fabric --threads 4 --reps 7
\`\`\`

The full run covers 640x360, 1280x720, 1920x1080 and 3840x2160.

## Reading results

- Lower milliseconds are better.
- direct_mt_over_vector above 1 means direct MT is slower; below 1 means vector decode MT is slower.
- Command bytes are scene-description size, not measured network traffic.
- Raw RGBA bytes are uncompressed output size.
- Compare timings only within the same runner/machine; checksums must match.

## Roadmap

1. Reproducible CPU baseline and vector-command decode comparison.
2. Vector transforms, clipping, command batching and incremental updates.
3. Tile-binned CPU vector rasterizer against this direct baseline.
4. Swarm transport with encode/decode, queue, network and compositor costs.
5. x86-64 and ARM64 comparison; claim a swarm advantage only from end-to-end evidence.

The GitHub Actions workflow runs the smoke tests and benchmark independently on x86-64 and ARM64 Linux runners.
