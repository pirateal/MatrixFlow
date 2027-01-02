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

## Initial tile benchmark findings (2027-01-02)

GitHub Actions run [53228645272](https://github.com/pirateal/MatrixFlow/actions/runs/53228645272) passed on both Ubuntu x86-64 and ARM64. Both test suites passed, all tile sizes produced exact matching checksums, and CSV artifacts were uploaded.

Representative 4K results, four workers, 5 measured repetitions after warm-up (milliseconds):

| Scene profile | Platform | Direct MT | 256px tile total | Direct / tile |
|---|---|---:|---:|---:|
| Sparse | x86-64 | 0.854 | 1.008 | 0.91x |
| Sparse | ARM64 | 0.942 | 0.838 | 1.16x |
| Medium | x86-64 | 6.824 | 6.436 | 1.05x |
| Medium | ARM64 | 4.231 | 4.299 | 0.99x |
| Large / overlapping | x86-64 | 14.028 | 9.968 | 1.41x |
| Large / overlapping | ARM64 | 12.833 | 6.521 | 1.97x |

At 1080p in the large/overlapping profile, 256px tiles measured 1.25x on x86-64 and 1.57x on ARM64. The 128px tile was slightly better on ARM64 in that case (1.72x). Tile-size optimum therefore depends on resolution and CPU architecture.

### Interpretation

This is the first evidence that tile binning can help: for scenes with many large, overlapping primitives, it avoids repeatedly testing every primitive in every horizontal band. At 4K, the 256px tile path beat the direct baseline in the large/overlapping profile on both architectures. Sparse scenes often did not benefit because binning and tile dispatch are additional overhead. Medium scenes were near break-even.

This is not evidence that distributed rendering is faster, and the scene set is still limited to rectangles and ellipses. The current renderer deliberately keeps painter's order and exclusive tile ownership to make exact output comparison possible. The next local optimization should be a persistent worker pool and more representative vector workloads before adding network costs.


## Stage 3: persistent CPU worker pool

`vector_fabric_pool.cpp` introduces a reusable C++17 worker pool. Worker threads are created once, sleep on a condition variable between frame jobs, and are reused to process tile IDs through an atomic work index. A frame dispatch is synchronous: the caller waits until every worker has completed its assigned tiles before reading the framebuffer or submitting another frame.

The pool benchmark compares three paths on identical deterministic scenes:

1. Direct horizontal-band rendering with threads created for each frame.
2. Tile-binned rendering with threads created for each frame.
3. Tile-binned rendering using the persistent pool.

The CSV separates tile-list construction (`bin_ms`), persistent-pool tile execution (`pool_render_ms`), and their sum (`pool_total_ms`). It also reports thread-per-frame tile time, direct baseline time, pool startup cost, tile occupancy, reference count and exact output checksum. Pool startup is a one-time cost, not silently added to each steady-state frame; include it separately when evaluating short-lived workloads. The test renders multiple frames through the same pool and checks every result against the direct baseline.

Run locally:

```sh
g++ -O3 -DNDEBUG -std=c++17 -pthread experiments/vector_fabric/vector_fabric_pool.cpp -o vector_fabric_pool
./vector_fabric_pool --quick --threads 4 --reps 3
./vector_fabric_pool --threads 4 --reps 7
```

GitHub Actions now compiles and tests this path on Ubuntu x86-64 and ARM64 and uploads a separate pool CSV for each architecture. Interpret results carefully: the pool path reuses worker threads, but the current experiment still rebuilds tile bins per scene and allocates a fresh framebuffer per frame. It does not yet prove an end-to-end rendering advantage. Next, use the results to decide whether to reuse bin storage, add cache-aware tile ordering, and then introduce a measured four-worker network experiment.


## Persistent-pool benchmark findings (2027-01-02)

GitHub Actions run [53231097373](https://github.com/pirateal/MatrixFlow/actions/runs/53231097373) completed successfully on Ubuntu x86-64 and ARM64. All three Python test modules passed on both architectures, including the repeated-frame pool checksum test. The full benchmark ran with four workers and seven measured repetitions after warm-up. CSV artifacts were uploaded for both platforms.

Representative 4K results (milliseconds; direct/pool ratio above 1 means the pool path including binning was faster):

| Scene | Platform | Direct MT | Threaded tile | Pool render | Binning | Pool total | Direct / pool total |
|---|---|---:|---:|---:|---:|---:|---:|
| Sparse | x86-64 | 1.207 | 1.204 | 1.057 | 0.089 | 1.146 | 1.05x |
| Sparse | ARM64 | 1.012 | 0.716 | 0.614 | 0.072 | 0.686 | 1.48x |
| Medium | x86-64 | 7.948 | 7.760 | 7.626 | 0.103 | 7.729 | 1.03x |
| Medium | ARM64 | 4.410 | 4.038 | 3.837 | 0.113 | 3.951 | 1.12x |
| Large / overlapping | x86-64 | 16.281 | 12.223 | 12.040 | 0.090 | 12.130 | 1.34x |
| Large / overlapping | ARM64 | 12.217 | 5.957 | 5.674 | 0.074 | 5.748 | 2.13x |

Pool construction took about 0.192 ms on the x86-64 runner and 0.147 ms on ARM64 in this run. This is a one-time cost per pool lifetime. In the dense 4K case, the persistent pool modestly improved on thread-per-frame tile execution as well as beating direct horizontal bands. Sparse and medium gains were smaller and should not be generalized from one CI run.

### What this establishes

- The persistent pool works on both x86-64 and ARM64 Linux; repeated frames produced exact checksums matching direct rendering.
- Reusing worker threads removes per-frame thread creation from tile execution, but does not remove bin construction, framebuffer allocation, or synchronization.
- Dense/overlapping scenes are the strongest current use case. Sparse scenes remain sensitive to scheduling and binning overhead.
- This remains a local multi-thread benchmark, not a distributed-rendering result. It does not include network transfer, serialization, remote scheduling, or result collection.

Next engineering step: retain/reuse tile-bin storage across frames, then benchmark static versus changing scenes and cache-oriented tile traversal. After those local costs are understood, build a four-worker distributed prototype with full end-to-end timing rather than assuming network scaling.


## Stage 4: frame and bin-storage reuse; tile traversal order

The persistent-pool benchmark now also exercises changing frames. It moves a deterministic quarter of the primitives between frames, clears and reuses the same framebuffer allocation, clears and refills existing tile-list vectors without discarding their capacity, and validates row-major and Morton/Z-order traversals against the direct renderer's exact checksum on every frame.

The additional `REUSE` CSV rows report bin rebuild time and pool render time separately, plus their sum. Tile-order construction is outside the render timing because the order depends only on the fixed tile grid and can be precomputed for a renderer instance. Frame clearing is also separate from tile execution; the current numbers should therefore be read as bin-rebuild plus tile-render cost, not full application frame latency.

GitHub Actions run [53233346193](https://github.com/pirateal/MatrixFlow/actions/runs/53233346193) passed on both Ubuntu x86-64 and ARM64. All direct-vs-tile checksum checks passed across the moving-frame sequence.

Representative 4K results, four workers (milliseconds):

| Scene | Platform | Tile | Bin rebuild | Row-major pool | Morton pool |
|---|---|---:|---:|---:|---:|
| Sparse | x86-64 | 256 | 0.036 | 1.020 | 1.095 |
| Sparse | ARM64 | 256 | 0.027 | 0.581 | 0.585 |
| Medium | x86-64 | 256 | 0.050 | 8.556 | 8.280 |
| Medium | ARM64 | 256 | 0.036 | 3.954 | 3.806 |
| Large / overlapping | x86-64 | 256 | 0.058 | 12.581 | 12.287 |
| Large / overlapping | ARM64 | 256 | 0.041 | 6.022 | 5.907 |

Morton order was slightly better in some medium/dense cases, nearly neutral in others, and worse for the sparse x86-64 case. These differences are small enough that more repetitions and less noisy dedicated hardware are needed before choosing it as a default. Row-major remains the simple baseline.

The reusable-list approach does show that rebuilding bins for these 3,000-primitive 4K scenes costs only about 0.03–0.10 ms on these runners. That is small relative to raster time in medium and dense scenes, so further bin-builder complexity is not justified yet. This is not a network/distributed result, and the benchmark does not include display/presentation costs.


### Traversal-order reuse correction (2027-01-02)

The moving-frame benchmark now constructs row-major and Morton tile-order arrays once per fixed tile grid, before entering the frame loop. Earlier versions rebuilt those arrays for every frame even though the README described them as precomputable. The order vectors are now genuinely reused; only primitive-to-tile membership is rebuilt as the scene moves. This removes repeated sorting/setup from the experiment and keeps the timed render path focused on tile execution.

The four-computer stage is next. It will use the existing authenticated MatrixFlow worker overlay rather than treating four processes on one host as four computers. Its report must separate command encoding, dispatch/queue delay, network transfer, remote render time, result transfer, and composition, with exact framebuffer checksums against the local baseline. No distributed speedup is claimed until that end-to-end test passes.
