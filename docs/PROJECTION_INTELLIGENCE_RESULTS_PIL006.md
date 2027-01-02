# MatrixFlow Projection Intelligence — PIL-006 Native C11 Tile Results

**Successful Hypercluster run:** [GitHub Actions #53259638274](https://github.com/pirateal/MatrixFlow/actions/runs/53259638274)

All four native CPU worker jobs and the aggregation job passed. The C11 kernel compiled independently on x86-64 and ARM64. Both architecture pairs passed output-parity checks.

## What changed

PIL-005 established that tiled mask generation in Python avoids full masks but is too slow because each tile incurs Python/NumPy dispatch and temporary-array overhead.

PIL-006 moved the local neighbour-update stage into a compiled C11 shared library. The C function:
- calculates per-axis factor coefficients while traversing the field;
- obtains the two periodic neighbour values along the selected axis;
- writes the updated value directly into the output field;
- allocates no full-size masks, per-element index arrays or per-element neighbour arrays;
- uses a bounded tile traversal with tile sizes 16, 32, 64 and 128.

NumPy still performs the global Fourier phase-manifold projection after each local pass. This isolates the local update as a native kernel but does not make the entire projection pipeline tile-local.

## Numerical parity

Maximum relative error against the NumPy full-mask reference:

- 1,024 samples: 2.10×10⁻⁷ to 2.17×10⁻⁷.
- 4,096 samples: 2.40×10⁻⁷ to 2.50×10⁻⁷.

Both x86-64/ARM64 pairs agreed on configurations and passed the 10⁻⁵ tolerance.

## Performance

Median end-to-end times include the native local update plus the NumPy FFT projection. The NumPy reference includes the full-mask vectorised local update and the same phase projection.

| Samples | Layout | NumPy reference | Best native tile | Native median | Speed ratio |
|---:|---|---:|---:|---:|---:|
| 1,024 | 2D | 0.399 ms | 64 | 0.388 ms | 1.03× |
| 1,024 | 4D | 0.494 ms | 128 | 0.514 ms | 0.96× |
| 4,096 | 2D | 0.592 ms | 64 | 0.661 ms | 0.90× |
| 4,096 | 4D | 0.894 ms | 64 | 0.954 ms | 0.94× |

The native implementation was about 2.2–3.4× faster than the Python tiled implementation from PIL-005. Against the vectorised NumPy baseline, it was essentially even at the small 2D setting but approximately 6–17% slower in the other settings.

This means the C11 kernel successfully removed the Python overhead, but the current scalar C implementation has not established a general throughput advantage over NumPy's vectorised kernels.

## Storage and allocation behaviour

At 4,096 elements:
- factor vectors: 2,048 B for 2D and 512 B for 4D;
- expanded full-mask pair avoided: 65,536 B;
- native per-tile dynamic index/coefficient/neighbour arrays: none.

At 1,024 elements:
- factor vectors: 1,024 B for 2D and 384 B for 4D;
- expanded full-mask pair avoided: 16,384 B.

The input/output field buffers and NumPy FFT workspace remain necessary. These results do not include process peak RSS or hardware cache-counter measurements; the demonstrated gain is specifically removal of explicit full-size mask and intermediate arrays in the native local update stage.

## Conclusions

1. C11 achieves numerical parity with the NumPy reference at approximately 2.5×10⁻⁷ relative error.
2. It removes the full-size coupling-mask arrays and per-element scratch arrays from the local update stage.
3. It improves markedly over the Python tile loop.
4. It does not yet beat the vectorised NumPy baseline consistently; the native operation remains scalar and the FFT projection remains global.
5. The next optimization should parallelise/vectorise the native local update and then measure whether that stage is large enough to matter relative to the FFT.

## Next gate: PIL-007 native parallel tile scale

Test the native local update at larger field sizes and multiple CPU thread counts, using a compiled parallel implementation. Keep per-stage timings for local update and FFT projection separately. This will show whether MatrixFlow's tile fabric can scale the local operation across the runner's CPU cores, or whether the global transform dominates.

## Artifacts

- [PIL-006 Hypercluster run and aggregate artifact](https://github.com/pirateal/MatrixFlow/actions/runs/53259638274)
- [PIL-006 native C workflow](../../.github/workflows/matrixflow-projection-native.yml)
