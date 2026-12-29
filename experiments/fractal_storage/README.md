# MatrixFlow Algorithmic and Inverse-Fractal Storage Lab

**Status:** experimental storage research. The 8K procedural control is exact; the inverse-fractal image model is intentionally lossy unless paired with its exact residual.

**Latest runner evidence:** [x86-64 + ARM64 results, including model sizes, PSNR and exact residual comparison](../../docs/hardware/MATRIXFLOW_FRACTAL_MODEL_STORAGE_RESULTS_2026-12-30.md) · [GitHub Actions run 52555462580](https://github.com/pirateal/MatrixFlow/actions/runs/52555462580).

This lab tests the idea that image data can sometimes be represented more compactly as a program that reconstructs it, rather than as a pixel array.

## Why two experiments?

### A. Known procedural origin: exact Mandelbrot model

The earlier MatrixFlow four-worker run generated a 7680×4320 grayscale Mandelbrot image (33,177,600 raw pixel bytes) and verified the distributed result against a serial reference.

- Successful previous run: [#52551716939](https://github.com/pirateal/MatrixFlow/actions/runs/52551716939).
- Previous pixel SHA-256: \`3fc7dc44b5320fd7befbfa5d2b87902b3c361eec86efbaa67a29e9becf358dd0\`.
- Previous PNG size: 1,293,722 bytes.

This lab stores a small JSON descriptor: algorithm version, dimensions, iteration limit, complex-plane bounds and pixel checksum. It then reloads that descriptor, regenerates the complete 8K image, and requires the reconstructed pixel SHA-256 to match the previous distributed output exactly.

This is an exact *procedural representation* of an image whose generating algorithm is known. The renderer source is shared decoder code; its size is reported separately from the per-image descriptor. This is not evidence that an arbitrary image can be represented by the Mandelbrot program.

### B. Unknown origin: reverse-fractal coding of real project data

The input is the repository's existing \`Architecture.png\`. It is fitted to a 128×128 grayscale working image for this initial encoding trial. The encoder searches for self-similar blocks rather than knowing the image's generating algorithm.

- Range blocks: 8×8.
- Domain blocks: 16×16, reduced to 8×8 by 2×2 averaging.
- Domain positions: 8-pixel search step.
- Eight geometric transforms: four rotations, with and without a horizontal reflection.
- Each range block stores a domain index, transform ID, quantized contrast and brightness offset.
- Contrast is constrained to \`[-0.95, 0.95]\` so every local transformation is contractive.
- The decoder starts from a flat image and iterates the stored transformations twelve times.

This is a compact block-based iterated-function-system (IFS) model. It is the reverse direction of the Mandelbrot generator: the encoder tries to discover a useful transformation program for input pixels it did not generate.

## Two storage modes for the unknown image

### Model-only

Store only the fractal transformation records. The decoded image is an approximation. The report measures:

- Model bytes and ratio against raw working pixels.
- Mean squared error (MSE).
- Mean absolute error (MAE).
- Peak signal-to-noise ratio (PSNR).
- Encoded and decoded runtime.

### Model plus exact residual

After decoding the approximation, compute the signed per-pixel difference against the original. Store the residual as signed 16-bit values compressed with zlib.

The exact bundle contains:
1. IFS model.
2. Compressed signed residual.

The test decompresses the residual, adds it to the model reconstruction and requires every source pixel to match. It compares the exact bundle with raw pixels, zlib-compressed raw pixels and the ordinary grayscale PNG.

This is the key experiment for the proposed storage technique: if the fractal model captures enough structure, it may reduce the residual enough to make the total exact representation smaller. If it does not, the size comparison will show that honestly.

## Architecture

~~~text
   Known 8K algorithm                       Unknown real image
          |                                        |
  parameters + version                    128x128 grayscale pixels
          |                                        |
          v                                        v
  native Mandelbrot renderer              8x8 range-block partition
          |                                        |
     8K pixel output                     search 16x16 domain blocks
          |                                        |
          v                              fit affine IFS transformations
  exact SHA-256 comparison                          |
          |                                        v
          |                                compact fractal model
          |                                        |
          |                                  iterative decoder
          |                                        |
          |                                approximate reconstruction
          |                                        |
          |                              original - reconstruction
          |                                        |
          |                                 compressed residual
          |                                        |
          |                                        v
          |                                exact pixel restoration
          v
  exact procedural storage
~~~

## Cache and MatrixFlow connection

The first version uses NumPy arrays for candidate-domain comparison. The domain pool and working image are small enough to fit comfortably in ordinary CPU cache on the tested runners, but cache residency is not reserved or assumed.

The next MatrixFlow-specific implementation can:

- Pack candidate transformations into FP4/LUT descriptors where the operation is representable.
- Search many domain candidates using bit-sliced or SIMD operations.
- Store block coordinates in multidimensional lattice order.
- Tile the encoder to L1/L2/L3 budgets.
- Use a hardware-style reading head to fetch the selected domain and apply the transform.
- Distribute independent range-block searches across CPU workers.

The current Python implementation is a reference encoder, not a claim that the FP4 circuit or cache-fused implementation has already been built.

## Reproduce locally

\`\`\`bash
python -m pip install numpy pillow
cc -O3 -std=c11 -fPIC -shared -fno-fast-math -ffp-contract=off \\
  experiments/fractal_storage/mandelbrot_kernel.c \\
  -o /tmp/libmatrixflow_mandelbrot.so

python experiments/fractal_storage/fractal_model_storage.py \\
  --input-image Architecture.png \\
  --output-dir fractal-results \\
  --label local \\
  --kernel-library /tmp/libmatrixflow_mandelbrot.so \\
  --kernel-source experiments/fractal_storage/mandelbrot_kernel.c

python experiments/fractal_storage/validate_report.py \\
  fractal-results/fractal-report-local.json
\`\`\`

## Interpretation boundaries

- A short algorithm descriptor can reproduce the exact Mandelbrot render because the generating program and its parameters are known.
- Searching for a fractal description of an unrelated image is a model-fitting problem. It is not guaranteed to discover a short or exact program.
- Ordinary fractal IFS image coding is lossy unless a residual or other exact correction stream is retained.
- The exact residual is deliberately counted in the storage totals. A small model by itself is not called a successful lossless compression result.
- The initial unknown-image benchmark is 128×128. It is a feasibility trial, not a claim that we have compressed arbitrary 8K photographs.
- Search time matters. An encoder that takes hours to discover a short code may still be useful for cold archival storage, but the cost must be measured.
- Algorithm metadata and reusable decoder code are separate accounting items. A shared decoder is not charged to every image when it is installed once, but its size is reported.

## Next steps after the first runner results

1. Sweep 4×4, 8×8 and 16×16 range blocks and compare rate-distortion curves.
2. Add multiscale/quadtree range partitions for edges, smooth regions and repeated textures.
3. Compare the exact model-plus-residual bundle against PNG and zlib on the same pixels.
4. Move domain search into a cache-blocked C implementation and then the FP4 bit-sliced circuit fabric.
5. Increase image dimensions only after the encoder's search cost and memory footprint are understood.
