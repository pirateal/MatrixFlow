# MatrixFlow Reversible Multidimensional Storage — Research Design

**Status:** experimental; separate branch; no merge to main.  
**Branch:** matrixflow-reversible-multidimensional-storage-v1.  
**Baseline:** matrixflow-fractal-model-storage-lab-v1.

## Purpose

Test whether a structured computational representation can reduce the bytes needed to preserve a known computation or an image while retaining exact reconstruction. The first workload is the existing Mandelbrot/fractal storage lab. This branch does not replace its source code or previous evidence.

The known-generator control and unknown-image coding problem must remain separate:

1. The 7,680×4,320 Mandelbrot render is regenerated from its algorithm descriptor and shared decoder. Its prior exact pixel hash is the canonical control.
2. The inverse-fractal experiment fits an iterated-function-system (IFS) model to Architecture.png resized to 128×128 grayscale. The model is approximate; exactness comes only from its signed residual.

No claim about FP4 reverse execution is made by the initial storage sweep. The prior distributed Mandelbrot workflow used a native binary64 Mandelbrot tile renderer, while a separate FP4 fabric preflight ran beside it. The actual earlier FP4 Mandelbrot replication kernel and numeric encoding must be identified before any predecessor-rank result can be called FP4 evidence.

## Research questions

- Does range-block size improve the exact model-plus-residual size?
- Does the number of IFS decoder iterations materially change residual entropy?
- Does compressing the model itself improve the total exact bundle?
- Can a committed-record volume preserve the selected model, residual and manifest?
- Can the controller read records in reverse append order and recover from a partial final record?
- Do x86-64 and ARM64 produce identical model, residual, volume and reconstruction hashes?

## First controlled sweep

Source image preprocessing is kept identical to the previous lab: convert to grayscale and fit to 128×128 with Lanczos resampling.

Sweep:
- Range blocks: 4×4, 8×8, 16×16.
- Domain blocks: twice the range block size.
- Domain search step: 8 pixels.
- Decoder iterations: 4, 8, 12, 24.
- Geometric transforms: the existing eight rotations/reflections.
- Coefficient encoding: the existing quantized signed contrast and brightness offset.
- Residual: exact signed little-endian 16-bit source-minus-reconstruction values, compressed with zlib level 9.

For each configuration record:
- Model bytes and hash.
- Compressed model bytes and codec selected.
- Raw and compressed exact residual sizes.
- Exact bundle size including the 12-byte bundle header.
- Model-only MSE, MAE, PSNR and residual Shannon entropy.
- Encode/decode time.
- Byte-exact restoration and source hash.

Compare every exact bundle against both zlib level-9 raw pixels and a PNG generated from the same 128×128 source pixels. The amplification denominator must include all decoder inputs and metadata; the experiment reports the exact bundle and the complete volume separately.

## Initial volume format MFVOL1

The first prototype is an append-only record stream:

- 16-byte volume header: magic, version and header CRC32.
- Each record contains magic, monotonically increasing sequence number, six unsigned 32-bit logical coordinates, one-byte record kind, payload length, SHA-256 digest, payload and a commit trailer.
- Record kinds currently used: 3=manifest, 1=reconstruction model, 2=exact residual.
- Six coordinates are logical; the current experiment uses them to tag selected model parameters and content channels.
- The controller scans committed records, verifies payload hashes and exposes reverse append-order reading.
- An incomplete final record is ignored and may be truncated to the last valid commit boundary before appending resumes.
- A hash failure in a committed record is reported as corruption. The prototype does not claim automatic repair from parity yet.

This is a format experiment, not yet a production filesystem, full directory tree, volume superblock scheme or parity implementation.

## Forward and reverse semantics

READ returns a stored record by directory/index. REVERSE_READ returns committed records in reverse append order. A future computational STEP_BACK operation must be separate: it will reverse or replay a saved computation rather than simply reading earlier archive records.

## Exactness policy

A successful model-only reconstruction is not necessarily lossless. A successful exact bundle must satisfy:
1. Decompress the stored model if needed.
2. Decode the model.
3. Decompress the signed residual.
4. Restore original values using specified integer arithmetic.
5. Match every original byte and the SHA-256 hash.

Cross-architecture validation compares deterministic bytes and metrics while excluding runtime measurements.

## FP4 follow-on

After the historical FP4 Mandelbrot source is recovered, record its exact numeric semantics: value encoding, signedness, rounding/truncation, overflow, complex multiply sequence and escape test. Enumerate the finite transition map exactly as implemented. For each output state, measure its predecessor set and entropy. Store a predecessor rank only when it can be decoded using the same transition table and parameter state. If the mapping has large preimage classes, rank coding may cost as much as storing the prior state; measure rather than assume.

The current branch does not substitute a newly invented nibble arithmetic for the historical FP4 implementation.

## Reproduction

Run matrixflow-reversible-storage-lab.yml on Ubuntu x86-64 and Ubuntu ARM64. Each runner regenerates the 8K known-generator control, runs the 12-configuration IFS sweep, writes an MFVOL1 container, tests torn-write recovery, and uploads artifacts. The final job checks deterministic cross-architecture results.

## Limitations

- The unknown-image input is only 128×128 grayscale.
- The current IFS search is a simple non-overlapping range-block model, not an advanced multiscale/quadtree coder.
- zlib and PNG are the baselines in this first iteration; Zstandard should be added in a later benchmark.
- The volume is a minimal record log; it does not yet implement a production directory, Merkle root, ECC, replicated superblocks or distributed storage.
- A compact model plus a large residual can be worse than ordinary lossless compression. Such a result is reported as a negative finding, not hidden.
