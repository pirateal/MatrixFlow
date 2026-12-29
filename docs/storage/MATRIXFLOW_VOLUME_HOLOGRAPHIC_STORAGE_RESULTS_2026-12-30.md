# MatrixFlow Volume-Holographic Storage Lab — Runner Results

**Date:** 2026-12-30  
**Branch:** `matrixflow-volume-holographic-storage-lab-v1`  
**Validation:** [GitHub Actions run #52559744227](https://github.com/pirateal/MatrixFlow/actions/runs/52559744227) — x86-64, ARM64 and cross-architecture comparison all passed.

**Scope statement:** these are results from a deterministic digital complex-baseband channel emulator and a digital MatrixFlow page controller. They are not measurements from a physical hologram, photosensitive medium, laser, camera, optical bench or rotating platter.

## 1. What was implemented

The lab combines four parts:

1. A virtual volume with 64 reference-frequency address codes. Each page is a 64×64 binary symbol map. Multiple pages are superimposed into the same complex-valued volume.
2. A read path that correlates the volume with the selected reference code, estimates phase and amplitude using a page-specific pilot, detects data symbols and applies extended Hamming SECDED (13,8).
3. A MatrixFlow controller that maps a 16-bit page identifier into four FP4 nibbles, uses LUT2 descriptors for symbol equality, and maintains a four-bit page state.
4. A SystemVerilog controller and testbench for the digital address comparator and state machine.

The virtual volume is a linear coherent multiplexing approximation. It does not solve Maxwell's equations, model a material's refractive-index modulation, calculate Bragg diffraction or represent the optical point-spread function of a real lens/camera.

## 2. GitHub runner validation

| Check | Ubuntu x86-64 | Ubuntu ARM64 |
|---|---:|---:|
| Architecture assertion | PASS | PASS |
| Python regression tests | 8/8 PASS | 8/8 PASS |
| MatrixFlow FP4 controller | PASS | PASS |
| SECDED fault injection | PASS | PASS |
| Icarus Verilog read-head simulation | PASS | PASS |
| Capacity sweep/report validator | PASS | PASS |
| Artifact uploaded | PASS | PASS |

The cross-architecture comparison also passed. The reports agreed on page counts, collisions, exact/failing pages, source and recovered hashes, error-correction outcomes, calibration outcomes and the MatrixFlow controller signatures.

### MatrixFlow control results

- Four-dimensional FP4 HoloAddress: **65,536** 16-bit page identifiers round-tripped exactly.
- LUT2 XOR descriptor: **0x6**; LUT2 OR descriptor: **0xE**.
- **256** FP4 symbol-pair comparisons and **64** Boolean LUT2 input combinations checked.
- Page-state transition table: **256 entries**, packed to **128 bytes**.
- Transition-image SHA-256 on both architectures:  
  `42b67cbafb4bd0f72910093f9ed8b2a01da8e7f51d8733c1ca8e2f9389e2f5e6`.
- SystemVerilog testbench: **262,400 exhaustive checks** — four complete 16-bit address sweeps (262,144 comparisons) plus all 256 state/event combinations.

The RTL is controller logic for a future read head. It is not an optical circuit and no FPGA synthesis or physical timing claim is made.

## 3. Page format and error correction

Each page uses:
- 256 bytes of original user payload (2,048 user bits);
- extended Hamming SECDED (13,8): 3,328 coded bits;
- a 128-bit page-specific pilot;
- padding to a 4,096-symbol page grid.

The user-data occupancy is therefore 2,048 / 4,096 = **50%** in this initial page format, before directory entries, redundant copies or any later physical optical overhead.

Fault injection produced:
- 256 one-bit errors injected, one in each codeword;
- all 256 corrected;
- exact original payload restored;
- zero uncorrectable codewords in this test;
- a separate two-bit error in one codeword was detected as uncorrectable.

This validates the chosen SECDED implementation against these fault patterns. It is not a general guarantee against arbitrary burst errors, analog distortion or all multi-bit error patterns.

## 4. Multiplexing capacity test

The fixed virtual volume has 64 distinct reference codes. The page identifier is a four-nibble FP4 address, but the channel itself has only 64 unique selection codes in this model. These are deliberately different address-space limits.

At 0.25 detector-noise standard deviation per real/imaginary component, 12-bit component quantization and no clipping, results were:

| Pages written | User payload | Exact pages | Failed pages | Reference-code collisions | Raw coded-bit errors |
|---:|---:|---:|---:|---:|---:|
| 1 | 256 B | 1 | 0 | 0 | 0 |
| 4 | 1 KiB | 4 | 0 | 0 | 0 |
| 8 | 2 KiB | 8 | 0 | 0 | 0 |
| 16 | 4 KiB | 16 | 0 | 0 | 0 |
| 32 | 8 KiB | 32 | 0 | 0 | 0 |
| 64 | 16 KiB | 64 | 0 | 0 | 0 |
| 65 | 16.25 KiB | 63 | 2 | 1 | 1,680 |

The 65-page run deliberately reuses the first reference code for a second page. The simulator writes that collision with the same reference phase; both pages therefore occupy the same channel address and cannot be independently separated. Two page checksums fail. This is the expected finite-codebook boundary, not an unexplained software error.

For the 65-page test the SECDED decoder corrected 214 codewords and flagged 264 uncorrectable codewords; whole-page checksum checks still rejected the two damaged pages. The remaining raw bit errors demonstrate why page-level cryptographic verification remains mandatory after ECC.

## 5. Reference calibration experiment

A reference-read detune of **+0.20 code bins** was applied to three pages (IDs 2, 7 and 13). The reader searched compensation values from -0.30 to +0.30 in 0.025 increments and selected **-0.225 bins**, leaving a residual of -0.025 bins. All three calibrated reads had zero raw coded-bit errors and exact payload checksums.

Important qualification: the uncalibrated reads also happened to decode exactly in this particular simplified noise configuration. The result demonstrates that the page-specific pilot provides a useful reference-lock estimate and that the digital controller can compensate the detune; it does not show that calibration was necessary to make these three pages recoverable.

## 6. Runner timings

The timings below are from one GitHub-hosted runner execution per architecture. “Write + expose” includes assembling all selected pages and quantizing/noising the volume. “Read all” is the combined time to demodulate and decode all pages in that sweep.

| Pages | x86 write + expose (ms) | x86 read all (ms) | ARM write + expose (ms) | ARM read all (ms) |
|---:|---:|---:|---:|---:|
| 1 | 27.40 | 2.04 | 13.82 | 1.11 |
| 4 | 20.29 | 6.95 | 11.69 | 3.89 |
| 8 | 27.05 | 13.89 | 16.58 | 7.54 |
| 16 | 40.18 | 42.23 | 26.38 | 15.10 |
| 32 | 67.44 | 54.51 | 46.22 | 39.98 |
| 64 | 114.12 | 110.95 | 85.42 | 60.53 |
| 65 | 114.95 | 134.21 | 87.12 | 81.88 |

These are exploratory implementation timings, not an x86-versus-ARM architecture ranking. Hosted-runner load, virtualization, interpreter overhead and one-run sample noise are not controlled.

## 7. Storage and cache accounting

The simulated volume is a fixed array of 64×64×64 complex64 samples: **2,097,152 bytes** of host memory. At 64 pages it represents only 16,384 user-payload bytes. The simulator is therefore a deliberately expensive computational model, not a compact storage format. Its array size must not be reported as the capacity of a physical holographic medium.

The CPU uses ordinary RAM and cache while performing the simulation. We did not reserve L1/L2/L3, prove cache residency, or treat cache as persistent storage. A future cache-local page controller should benchmark bounded page tiles and report the actual working set.

## 8. What this tells us

The first digital experiment establishes a useful functional baseline:

- a MatrixFlow 4D FP4 address can describe 65,536 logical page IDs;
- a bounded reference codebook can separate a corresponding number of pages in this channel model;
- page-specific pilots support reference selection and detune estimation;
- SECDED can correct its defined single-bit fault pattern;
- page hashes stop corrupted pages from being silently accepted;
- an FP4-described state controller can be tested as synthesizable-style RTL and exhaustively exercised in Icarus Verilog;
- the data path and control signatures are deterministic across x86-64 and ARM64.

It does **not** establish optical density, real-medium page capacity, write endurance, retention, optical read speed, physical losslessness, laser safety or a working holographic hard drive.

## 9. Next experiment

The next model should make the page channel less ideal before we design an optical bench:

1. Add 2D translation, rotation and blur/point-spread effects.
2. Add spatially varying page brightness and phase distortion.
3. Replace perfectly orthogonal frequency bins with angle/shift-style codebooks and measure their cross-correlation.
4. Sweep dynamic range and page count to find the point where ECC can no longer sustain exact-page recovery.
5. Compare a larger soft-decision code (such as LDPC) with the current SECDED baseline.
6. Only after the digital model has meaningful image-plane impairments should we move to a single static optical coupon and a safe, enclosed SLM/DMD bench.

## Artifacts

- [x86-64 runner report ZIP](https://github.com/pirateal/MatrixFlow/actions/runs/52559744227/artifacts/18161905542)
- [ARM64 runner report ZIP](https://github.com/pirateal/MatrixFlow/actions/runs/52559744227/artifacts/18161460714)
- [GitHub Actions run #52559744227](https://github.com/pirateal/MatrixFlow/actions/runs/52559744227)
- [Architecture proposal](MATRIXFLOW_VOLUME_HOLOGRAPHIC_STORAGE_ARCHITECTURE.md)
