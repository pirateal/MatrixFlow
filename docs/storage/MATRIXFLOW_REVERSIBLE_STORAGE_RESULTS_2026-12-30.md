# MatrixFlow Reversible Storage — Results 2026-12-30

**Branch:** \`matrixflow-reversible-multidimensional-storage-v1\`  
**Status:** experimental; kept separate; nothing merged to \`main\`.  
**Main workflow:** [GitHub Actions #52588634018](https://github.com/pirateal/MatrixFlow/actions/runs/52588634018)  
**Branch:** https://github.com/pirateal/MatrixFlow/tree/matrixflow-reversible-multidimensional-storage-v1

## Executive findings

1. The known Mandelbrot generator is an excellent procedural reconstruction control: its 7,680×4,320 output (33,177,600 grayscale bytes) is regenerated with the prior exact pixel SHA-256 using a 435-byte model descriptor and a 1,399-byte shared C decoder source. This is not general-purpose image compression; it is a compact description of a known deterministic generator. The compiled decoder binary and execution environment are not included in the quoted descriptor-plus-source ratio.
2. The current inverse-fractal IFS model is compact but its exact residual is too large. Its best tested exact bundle is 13,078 bytes, still 1.805× the raw zlib stream and 1.751× the PNG of the 128×128 source.
3. The initial append-only MFVOL1 tape prototype passed append, reverse record traversal, exact model/residual reconstruction, torn-tail recovery and committed-payload hash-damage detection. It is a minimal record log, not yet a production storage medium.
4. The reversible integer 5/3 wavelet is exact and cross-architecture deterministic, but our current coefficient coders do not beat direct conventional compression on either test image.
5. The MatrixFlow 16-symbol reversible lattice transform is also exact, but applying it to pixel nibbles makes both images substantially less compressible. The best setting is to skip the transform and use direct LZMA.

The useful outcome so far is not a new compression win. It is an exact reconstruction baseline, a tested volume-record prototype, and measured negative results that eliminate some tempting approaches.

## 1. Known-generator Mandelbrot control

The existing fractal-storage branch's C kernel is a native binary64 Mandelbrot renderer. It is not the historical FP4 Mandelbrot implementation referred to in earlier MatrixFlow work; that original FP4 arithmetic kernel has not yet been located.

The new workflow rebuilt and reran the 7,680×4,320 renderer on x86-64 and ARM64. Both reproduced the same pixel SHA-256:

\`3fc7dc44b5320fd7befbfa5d2b87902b3c361eec86efbaa67a29e9becf358dd0\`

| Item | Bytes |
|---|---:|
| Raw grayscale output | 33,177,600 |
| Per-image descriptor | 435 |
| Shared C decoder source | 1,399 |
| Descriptor + shared source | 1,834 |

This gives 76,270:1 against raw pixels for the descriptor alone, or approximately 18,090:1 when the shared decoder source is counted once. It demonstrates procedural reconstruction of a known generated object. It does not show that arbitrary Mandelbrot-like images can be compressed at that ratio, and it does not count a compiled binary, compiler, runtime, or host environment.

## 2. Inverse-fractal IFS sweep with exact residuals

**Source:** \`Architecture.png\`, fitted to 128×128 grayscale using the existing lab's preprocessing.

**Sweep:** 4×4, 8×8 and 16×16 range blocks, each with 4, 8, 12 and 24 decoder iterations. Every configuration stores an exact signed residual, rather than treating the approximate IFS output as lossless.

Source size and baselines:

| Baseline | Bytes |
|---|---:|
| Raw pixels | 16,384 |
| zlib level 9 | 7,245 |
| PNG | 7,468 |

Best configuration: 16×16 range block, 24 decoder iterations.

| Component | Bytes |
|---|---:|
| Compressed model | 273 |
| Compressed exact residual | 12,793 |
| Bundle header | 12 |
| **Exact bundle** | **13,078** |

The bundle reconstructs every source byte exactly, but is 1.805× larger than the zlib baseline and 1.751× larger than PNG. The complete MFVOL1 test volume was 13,847 bytes (including volume records and header), or 1.183:1 against the 16,384 raw pixel bytes.

Interpretation: the model is small, but the residual carries most of the image. Model-only PSNR is not a lossless-storage metric. This predictor should not be promoted as a compression win without a better predictor or a much more compressible residual.

## 3. MFVOL1 append-only tape prototype

The prototype is in \`experiments/reversible_storage/tape_volume.py\`.

Initial record structure:
- Header: magic, version and CRC.
- Record: sequence, six unsigned logical coordinates, record kind, payload length, SHA-256 digest, payload and commit trailer.
- Current record types: manifest, reconstruction model and exact residual.
- Reader scans committed records, verifies their hashes, and can return them in reverse append order.
- A partial final record can be truncated to the last valid commit boundary before new appends.
- A corrupt committed payload is reported as corruption; automatic parity repair is not implemented.

Tests passed for:
- Sequential append and scan.
- Reverse record order.
- Exact readback and reconstruction.
- Interrupted final write recovery.
- Detection of a payload bit flip.

The six coordinates are logical address fields; the first prototype does not yet implement a complete 6D directory, random coordinate seek, shard allocation, Merkle root, ECC, replicated superblocks or distributed replication. Archive rewind and computational step-back remain distinct future controller operations.

## 4. Reversible integer 5/3 wavelet

The implementation in \`experiments/reversible_storage/reversible_wavelet.py\` uses integer lifting with symmetric edge extension. The inverse restored all source samples exactly for 1D tests and 2D images at transform levels 1–4.

The sweep compared 12 configurations per dataset: four transform depths and three coefficient coders (zlib int16, zlib byte-shuffled int16, and zlib zigzag-varint). A 12-byte bundle-header allowance is included in reported container sizes.

| Dataset | Direct baseline | Best wavelet configuration | Wavelet container | Relative to direct baseline |
|---|---:|---|---:|---:|
| Architecture image 128×128 | zlib 7,245 B; PNG 7,468 B | 4 levels, zigzag-varint + zlib | 9,920 B | 1.369× zlib; 1.328× PNG |
| Mandelbrot 128×128 | zlib 1,576 B; PNG 2,822 B | 1 level, zigzag-varint + zlib | 4,548 B | 2.886× zlib; 1.612× PNG |

The wavelet coefficients require signed 16-bit range in this test (best configuration coefficient ranges: −220..251 for the architecture image and −263..329 for Mandelbrot). Byte shuffling improves the fixed-width coefficient stream, but zigzag-varint plus zlib is the smallest of the tested wavelet coders.

Interpretation: this is a successful reversible transform, not a compression improvement. The transform expands the representation enough that the generic coefficient coding cannot catch up with direct PNG/zlib.

## 5. MatrixFlow reversible 4-bit state-lattice transform

The repo's \`experiments/moe_expert_v1/fp4_reversible_lattice.py\` defines a bijective shear over MatrixFlow's 16-symbol state alphabet:

\`y[i] = x[i] XOR ((5*x[i-1] + 3) mod 16)\`

The new image experiment splits each 8-bit pixel into low/high nibbles, applies the lattice transform across selected axes, packs the states back into bytes, compresses them, then decodes and verifies the original image hash. It sweeps five variants (no transform, XY, YX, XYZ and ZYX) with zlib-9, bz2-9 and lzma-6.

Terminology: this is a reversible transform on 4-bit symbols 0–15. It is not IEEE FP4 floating-point multiplication or a new FP4 Mandelbrot arithmetic implementation.

| Dataset | Direct LZMA container | Best transformed variant | Transformed container | Relative to direct LZMA |
|---|---:|---|---:|---:|
| Architecture image 128×128 | 6,556 B | YX + LZMA-6 | 10,344 B | 1.578× |
| Mandelbrot 128×128 | 1,440 B | YX + LZMA-6 | 3,800 B | 2.639× |

The transform is exactly reversible in all 15 configurations per dataset, but none improves compression. The direct untransformed stream wins. This is evidence that the current neighbour-coupling shear disrupts spatial correlations that the conventional codecs exploit.

The appropriate next design is an adaptive per-tile representation selector. It should measure a small set of candidate transforms, include their metadata cost, and store the identity transform when mixing does not help.

## 6. Cross-architecture validation and artifacts

Final combined run [#52588634018](https://github.com/pirateal/MatrixFlow/actions/runs/52588634018) completed successfully:
- Ubuntu x86-64 storage job: pass.
- Ubuntu ARM64 storage job: pass.
- Cross-architecture deterministic comparison: pass.

The x86-64 and ARM64 runs produced identical source hashes, model/residual results, wavelet coefficients, lattice encodings, exact reconstruction hashes and deterministic selected configurations. Runtime measurements are architecture-specific and are not used as equality criteria.

Earlier wavelet-only validator run [#52587986589](https://github.com/pirateal/MatrixFlow/actions/runs/52587986589) also passed. Its predecessor run had exposed a comparison-script issue: it compared whole result objects including timing fields. The validator was corrected to compare deterministic fields only.

Artifacts from the final combined run:
- [x86-64 runner artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52588634018/artifacts/18172914357)
- [ARM64 runner artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52588634018/artifacts/18173532578)

## 7. Next experiments

Priority order:

1. Recover the historical FP4 Mandelbrot source, its exact nibble/value semantics, rounding, overflow, complex operation sequence and escape test. The present binary64 renderer and 16-symbol lattice transform must not be substituted for it.
2. Once found, exhaustively enumerate the actual finite FP4 transition map for each fixed parameter state. Measure predecessor-set cardinalities and entropy before implementing predecessor-rank coding. Do not assume one branch bit is enough.
3. Capture small FP4 orbit traces and compare three exact approaches: full state storage, sparse checkpoints plus replay, and reversible lifting/rank data.
4. Add adaptive per-tile selection among identity, reversible transforms, IFS rule + exact residual, and raw lossless blocks.
5. Extend MFVOL1 only after these data paths are sound: indexed 6D directory, independent tile reads, a journal/superblock scheme, ECC, block groups and fault-injection recovery.
6. Add Zstandard and a larger image/zoom corpus before claiming codec superiority. Compare complete protected volume size, not just coefficient or model size.

The strongest current evidence is the known-generator Mandelbrot descriptor and exact reconstruction path. The next important scientific question is how much information the *historical FP4 computation* discards at each transition, and how compactly that lost information can be represented.
