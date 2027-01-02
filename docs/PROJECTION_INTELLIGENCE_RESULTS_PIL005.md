# MatrixFlow Projection Intelligence — PIL-005 Tiled Projection Results

**Successful Hypercluster run:** [GitHub Actions #53259371043](https://github.com/pirateal/MatrixFlow/actions/runs/53259371043)

All four CPU worker jobs and the aggregation job passed. Both architecture pairs reported numerical parity within the configured tolerance.

## Research question

PIL-004 factorised per-axis masks reduced persistent coupling parameters, but its execution expanded them into full-size temporary arrays. PIL-005 tested a direct tiled implementation that evaluates per-axis factors and neighbour values by flattened tile indices, without materialising the two full-size masks.

The global phase-manifold projection remains an FFT after each local interaction pass. Therefore PIL-005 is a tiled local-interaction kernel, not a fully tiled end-to-end transform.

## Numerical correctness

Maximum relative output error against the full-mask reference ranged from:

- 1,024 samples: 2.07×10⁻⁷ to 2.09×10⁻⁷.
- 4,096 samples: 2.30×10⁻⁷ to 2.41×10⁻⁷.

All four workers passed parity tests for tile sizes 16, 32, 64 and 128. The aggregator confirmed matching topology/tile configurations and per-worker errors below 10⁻⁶ across x86-64 and ARM64.

## Performance results

The current tiled implementation is written in Python/NumPy and uses a Python loop over tiles. It is deliberately an allocation-avoiding correctness prototype, not yet an optimized native kernel.

| Samples | Layout | Reference median | Tile 16 | Tile 32 | Tile 64 | Tile 128 |
|---:|---|---:|---:|---:|---:|---:|
| 1,024 | 2D | 0.418 ms | 4.396 ms | 1.883 ms | 1.106 ms | 0.760 ms |
| 1,024 | 4D | 0.512 ms | 4.312 ms | 2.452 ms | 1.520 ms | 1.080 ms |
| 4,096 | 2D | 0.648 ms | 11.241 ms | 4.845 ms | 2.764 ms | 1.757 ms |
| 4,096 | 4D | 0.877 ms | 11.529 ms | 6.252 ms | 3.633 ms | 2.390 ms |

The largest tile (128) was the fastest tiled configuration, but still slower than the vectorised full-mask NumPy reference:
- 1,024 samples: 0.47–0.55× reference speed.
- 4,096 samples: 0.37× reference speed.

This is expected to be dominated by Python dispatch and the per-element Python-level indexing/coordinate work. It is not evidence that tiling itself is slower in compiled code.

## Scratch estimate and storage

The tile-local coefficient/index/neighbour scratch estimate uses 128 bytes per tile cell. It excludes the full input/output fields and FFT workspace, which are still required by this hybrid algorithm.

At 4,096 samples, the expanded pair of complex masks is 65,536 bytes:
- tile 16 estimate: 2,048 bytes (32× smaller);
- tile 32 estimate: 4,096 bytes (16× smaller);
- tile 64 estimate: 8,192 bytes (8× smaller);
- tile 128 estimate: 16,384 bytes (4× smaller).

At 1,024 samples, the expanded pair is 16,384 bytes, and the tile 16 estimate is 2,048 bytes (8× smaller). These are explicit scratch estimates, not measured peak RSS or hardware cache-counter data.

## Conclusions

1. The tile-local arithmetic matches the full-mask result to approximately 2.4×10⁻⁷ relative error.
2. It avoids full-size neighbour-mask materialisation.
3. Smaller tile sizes provide lower scratch estimates but much higher Python overhead; 128 is the fastest tested tile.
4. The current Python implementation is slower than the vectorised baseline and is not a performance win.
5. The result justifies a native C implementation: calculate separable mask coefficients and neighbour updates directly within a tile, then retain the existing FFT projection between iterations.
6. A fully cache-local transform still needs separate work; the FFT phase projection is currently global.

## Next gate: PIL-006 native CPU tile kernel

Implement the local neighbour-update stage in compiled C11, keeping the phase projection and correctness reference in NumPy. Compare:
- Python tiled kernel;
- compiled tile kernel;
- full-mask vectorised NumPy reference.

Measure exact parity, median runtime, persistent factor bytes and temporary scratch estimates on x86-64 and ARM64. Keep the FFT and local-coupling costs reported separately so improvements are not overstated.

## Artifacts

- [PIL-005 Hypercluster run and aggregate artifact](https://github.com/pirateal/MatrixFlow/actions/runs/53259371043)
- [PIL-005 workflow](../../.github/workflows/matrixflow-projection-tile.yml)
