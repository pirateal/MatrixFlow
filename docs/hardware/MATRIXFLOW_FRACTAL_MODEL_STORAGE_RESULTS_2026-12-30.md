# MatrixFlow Algorithmic and Inverse-Fractal Storage — runner results

**Date:** 2026-12-30 (Australia/Sydney)  
**Branch:** \`matrixflow-fractal-model-storage-lab-v1\`  
**Workflow:** [MatrixFlow Fractal Model Storage Lab](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-fractal-model-storage-lab.yml)  
**Run:** [52555462580 — all three jobs successful](https://github.com/pirateal/MatrixFlow/actions/runs/52555462580)

## Result

<badge color="success">3/3 jobs passed</badge>

- Ubuntu x86-64 generated and validated both storage experiments.
- Ubuntu ARM64 generated and validated both storage experiments.
- Cross-architecture validation confirmed identical model and reconstruction hashes.

The run used NumPy 2.2.6 and Pillow 11.2.1 on both architectures.

## A. Exact algorithmic storage of the 8K Mandelbrot image

The earlier four-worker MatrixFlow run [#52551716939](https://github.com/pirateal/MatrixFlow/actions/runs/52551716939) generated a 7680×4320 grayscale image with 254 iterations and compared the result against a serial reference.

Its pixel SHA-256 was:

\`\`\`text
3fc7dc44b5320fd7befbfa5d2b87902b3c361eec86efbaa67a29e9becf358dd0
\`\`\`

The new single-runner decoder regenerated the 33,177,600 pixels and matched this exact hash on both x86-64 and ARM64.

| Measurement | Result |
|---|---:|
| Pixels | 33,177,600 |
| Raw 8-bit grayscale bytes | 33,177,600 |
| Per-image JSON algorithm descriptor | 435 bytes |
| Shared C decoder source | 1,399 bytes |
| Descriptor + shared source | 1,834 bytes |
| Newly generated PNG | 1,223,681 bytes |
| x86-64 render time | 6.352 s |
| ARM64 render time | 4.799 s |

The descriptor-to-raw ratio is approximately **76,270:1**. Counting the shared C source as though it were carried with this one image gives approximately **18,090:1**.

This is exact procedural storage of a known generated image. The renderer and algorithm version are shared decoder code; the per-image descriptor contains the parameters and expected pixel checksum. It is not a method for representing arbitrary photographs in 435 bytes.

The previous distributed renderer produced a 1,293,722-byte PNG. The new PNG is smaller because the encoding settings differ; the pixel bytes match exactly, which is the relevant storage-integrity test.

## B. Reverse-fractal encoding of real image data

Input: the repository's \`Architecture.png\`, fitted to a 128×128 grayscale working image.

The encoder partitioned it into 256 range blocks of 8×8. For each range block it searched reduced 16×16 domain blocks, with eight rotations/reflections, then fitted a quantized contrast and brightness transform. The decoder iterated those transformations twelve times from a flat initial image.

### Model-only mode

| Measurement | Result |
|---|---:|
| Original working pixels | 16,384 bytes |
| Fractal model | 1,041 bytes |
| Model-only ratio vs raw pixels | 15.74:1 |
| MSE | 1,234.7 (approximately) |
| MAE | 26.9 (approximately) |
| PSNR | 17.227 dB |
| x86-64 encoder | 0.165 s |
| ARM64 encoder | 0.182 s |
| x86-64 decoder | 0.072 s |
| ARM64 decoder | 0.051 s |

The quality score is relatively low. The model is compact because it stores a small transformation record per block, but its approximation does not preserve enough detail for high-fidelity image reconstruction.

### Exact model-plus-residual mode

The encoder computed the signed difference between the original pixels and the decoded approximation, stored it as 16-bit residual data and compressed it with zlib. The decoder restored every pixel exactly.

| Measurement | Result |
|---|---:|
| Fractal model | 1,041 bytes |
| Compressed exact residual | 12,569 bytes |
| Exact bundle (model + residual + header) | 13,622 bytes |
| Ordinary zlib-compressed raw pixels | 7,245 bytes |
| Ordinary grayscale PNG | 7,468 bytes |
| Exact recovery | PASS |

The exact bundle is about **1.88× larger than zlib** and about **1.82× larger than the PNG**. It is still smaller than the uncompressed 16,384-byte pixels, but it does not beat the existing lossless baselines.

This is a valuable negative result. The reverse-fractal representation is real and decodes, but this first model does not explain enough image structure to make the exact residual competitive.

## Cross-architecture validation

The x86-64 and ARM64 reports matched on:

- The exact 8K Mandelbrot pixel hash.
- The original \`Architecture.png\` file hash.
- The 128×128 grayscale working-image hash.
- The IFS model byte count and SHA-256.
- The lossy reconstruction hash.
- The exact residual reconstruction hash.
- The compressed residual and complete bundle sizes.

No architecture-specific output differences were observed in this run.

## Artifacts

- [x86-64 report, models and reconstructions](https://github.com/pirateal/MatrixFlow/actions/runs/52555462580/artifacts/18159271295)
- [ARM64 report, models and reconstructions](https://github.com/pirateal/MatrixFlow/actions/runs/52555462580/artifacts/18159247707)

Artifacts are subject to GitHub's configured expiration date.

## Interpretation

1. **The known-generator experiment is a strong positive control.** A 435-byte descriptor recreated the earlier 8K Mandelbrot pixels exactly. This validates an algorithm-as-storage pathway when the generating rule is known.
2. **The unknown-image experiment verifies the inverse direction.** It discovered a compact block transformation program that reconstructed an approximation of an image it did not generate.
3. **The exact residual makes the system reversible, but the first residual is too large.** The bundle was worse than zlib and PNG for this test.
4. **The next opportunity is better model discovery.** More suitable range partitions, multiscale domains, overlapping search, larger domain pools, richer transform families and FP4-assisted search may let the model explain more of the source.
5. **This is established fractal-image-coding territory, not yet a new general-purpose storage breakthrough.** MatrixFlow's potential contribution is to make model search and reconstruction multidimensional, cache-aware and circuit-driven, then demonstrate better rate-distortion or exact compression than established baselines.

## Next experiments

- Compare 4×4, 8×8 and 16×16 range blocks over the same source image.
- Add quadtree partitioning, with smaller blocks around edges and larger blocks in smooth regions.
- Search domain blocks at multiple scales and compare all eight geometric transforms.
- Try multiple IFS iterations and coefficient precision levels.
- Add a high-entropy control image to show when the approach cannot find useful structure.
- Compare all exact bundles against PNG, zlib and other conventional lossless formats.
- Move domain search into cache-blocked C, then the FP4 bit-sliced fabric, measuring encoder cost and cache working-set size.
