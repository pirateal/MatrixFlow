# MatrixFlow Vector Fabric (MVF)

CPU-only experimental rendering engine, isolated from existing MatrixFlow runtime paths.

## Stage 1: vector command baseline

- Direct 1T: primitive structures and common raster kernel on one CPU thread.
- Direct MT: same structures/kernel, parallelized over disjoint horizontal framebuffer bands.
- Vector decode MT: fixed-width 24-byte vector commands are decoded, then use the same raster kernel and row-band scheduler.

The first benchmark showed that command encoding alone does not accelerate rasterisation. Treat this as a useful baseline, not a failed experiment.

## Stage 2: tile-binned renderer

`vector_fabric_tiles.cpp` adds a separate tile execution path:
- Deterministic rectangle/ellipse scenes with sparse, medium and large/overlapping primitive profiles.
- Primitive bounding boxes are binned into 32, 64, 128 and 256-pixel tiles.
- Each tile has exclusive framebuffer ownership; workers claim tile IDs through an atomic work index.
- Primitive indices remain in source order inside each tile, preserving painter's-order overlap semantics.
- Reports direct multithreaded time, binning time, tile rendering time, total tile time, speed ratio, tile occupancy, primitive-to-tile references and exact framebuffer checksum.

The binning stage and render stage are timed separately. The total includes both, and includes tile dispatch/thread startup. The direct baseline uses the same worker count and thread-start model. No speedup is assumed.

## Build and run

Requires C++17 and the standard library only. No GPU, CUDA or graphics API.

```sh
g++ -O3 -DNDEBUG -std=c++17 -pthread experiments/vector_fabric/vector_fabric_tiles.cpp -o vector_fabric_tiles
./vector_fabric_tiles --quick --threads 4 --reps 5
./vector_fabric_tiles --threads 4 --reps 7
```

The full benchmark covers four resolutions, three scene profiles and four tile sizes. Run on both x86-64 and ARM64 Linux runners. Compare timings only within the same runner/machine; checksums must match across tile sizes for each scene.

## Interpretation

- `direct_over_tile` greater than 1 means the tile path was faster for that measured case; below 1 means it was slower.
- `bin_ms` is the cost of assigning primitives to intersecting tiles.
- `tile_render_ms` is the parallel tile rasterisation stage.
- `tile_total_ms` includes binning and tile rendering.
- `primitive_tile_refs` measures replication of primitive references across tile lists; it is not pixel work.
- A speedup is meaningful only if stable across repeated runs and not caused by a noisy baseline.

## Roadmap

1. Reproducible CPU baseline and vector-command decode comparison.
2. Tile-binned CPU renderer and tile-size / scene-density study.
3. Persistent worker pool and cache-aware scheduling if measurements justify them.
4. Four-worker distributed transport with serialization, queue, network, scheduling and compositing costs included.
5. Eight-node swarm qualification; only claim an advantage from end-to-end evidence.

The GitHub Actions workflow tests and benchmarks independently on x86-64 and ARM64 Linux runners.
