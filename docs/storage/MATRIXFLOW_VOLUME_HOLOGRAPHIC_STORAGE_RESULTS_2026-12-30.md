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

## 9. Spatial impairment and oversampled-page experiment

**Validation:** [GitHub Actions run #52562732684](https://github.com/pirateal/MatrixFlow/actions/runs/52562732684) — x86-64, ARM64 and the cross-architecture comparison all passed.

This follow-on adds image-plane impairments to each page before its coherent reference carrier is placed in the virtual volume. The page is no longer a bare 64×64 binary bitmap. It uses a 160×160 detector grid with:

- four page-specific 16×16 corner fiducials for geometric registration;
- 128 distributed, page-specific pilot symbols;
- 2×2 detector-pixel cells for every pilot and SECDED-coded symbol;
- a 20-pixel guard around the central pilot/data region;
- affine illumination and phase gradients, blur, rotation and translation;
- deterministic detector noise and the same 12-bit real/imaginary volume quantizer.

The read-head searches a bounded angle/translation grid using the corner fiducials. It averages each 2×2 symbol cell, fits low-order phase and illumination planes from the distributed pilots, detects coded bits, applies SECDED and verifies the original page SHA-256.

The 2×2 layout is a deliberate trade: four detector samples per coded symbol consume more page area, but interpolation and small spatial shifts are less likely to turn neighbouring bits into one another. The original one-pixel-per-bit format recovered only 4/16 pages in the first spatial trial. The improved page format recovered 15/16 under the same mild profile. That is a meaningful improvement, but still not perfect lossless storage at this impairment level.

### Mild spatial profile: page-count sweep

| Multiplexed pages | Exact pages | Failed pages | Raw coded-bit errors | Corrected codewords | Uncorrectable codewords |
|---:|---:|---:|---:|---:|---:|
| 1 | 1/1 | 0 | 0 | 0 | 0 |
| 8 | 7/8 | 1 | 77 | 75 | 1 |
| 16 | 15/16 | 1 | 161 | 155 | 3 |
| 32 | 27/32 | 5 | 336 | 314 | 11 |
| 64 | 54/64 | 10 | 650 | 608 | 21 |
| 65 | 53/65 | 12 | 1,685 | 833 | 248 |

The 65-page case also has one reference-code collision. Thus, the extra failures beyond 64 pages reflect both ordinary spatial/cross-talk degradation and the forced address alias. The 64-page spatial run has no reference-code collision, yet only 54 pages pass the exact SHA check. In this model, the 64-code selector limit is not the same thing as 64 reliably recoverable pages once realistic-ish spatial impairments are introduced.

For the 16-page mild profile, the mean fiducial correlation score was 0.829. The mean absolute rotation correction error was 0.1875 degrees. One page still exceeded the current SECDED correction budget: the reader detected uncorrectable codewords and the page SHA check rejected it. The controller did not silently return bad data.

### Stronger spatial challenge

A 16-page challenge profile increased the phase/illumination gradients and blur/rotation/translation severity, and raised detector noise from 0.25 to 0.45 per complex component:

| Pages | Exact | Failed | Raw errors | Corrected codewords | Uncorrectable codewords |
|---:|---:|---:|---:|---:|---:|
| 16 | 5 | 11 | 306 | 272 | 16 |

This is a deliberately harsher synthetic condition, but it shows the current page code and read-head calibration are not enough for robust operation over that impairment range. A stronger code, interleaving, improved registration and soft-decision decoding are appropriate next steps.

### x86-64 and ARM64 agreement

The x86 and ARM reports produced exactly the same spatial logical outcomes:
- mild page-count sweep exact/fail counts: 1/1, 7/8, 15/16, 27/32, 54/64 and 53/65;
- identical raw error counts, corrected and uncorrectable codeword counts;
- identical source/recovered object hashes, page-collision count and page-level outcomes;
- identical MatrixFlow FP4 controller signatures.

The cross-architecture job passed after comparing both spatial report files. Timing values differ between hosted runner instances and are not used as correctness gates.

### Spatial runner timings

| Pages | x86 write (ms) | x86 read all (ms) | ARM write (ms) | ARM read all (ms) |
|---:|---:|---:|---:|---:|
| 1 | 80.79 | 147.01 | 70.69 | 221.63 |
| 8 | 92.16 | 1,178.17 | 98.31 | 1,746.73 |
| 16 | 152.89 | 2,369.91 | 144.70 | 3,476.42 |
| 32 | 197.39 | 4,760.49 | 240.49 | 6,971.49 |
| 64 | 364.45 | 9,414.30 | 453.44 | 13,850.27 |
| 65 | 343.19 | 9,489.41 | 433.61 | 14,154.78 |

Each reading includes a 125-candidate fiducial registration search per page plus pilot equalisation, so this is an intentionally expensive reference algorithm, not an optimized read-head implementation. The 160×160×64 complex64 virtual-volume array occupies **13,107,200 bytes** in host memory. It is still a computational surrogate, not a physical medium capacity measurement.

### Interpretation

This experiment moves the digital channel closer to a page-camera read head, but remains an approximation. It applies chosen image-plane transforms to complex pages before adding their abstract frequency-coded volume fields. It does not solve diffraction, Bragg selectivity, refractive-index dynamics, speckle, lens aberration, SLM pixel response or material scatter. The reference-frequency channels remain idealized and the page distortions are synthetic, bounded profiles.

The strongest result is not “we have a holographic hard drive”. It is that a MatrixFlow-controlled 2×2 spatial page format, fiducials, pilot equalisation, SECDED and exact checksums can recover most pages under a controlled spatial distortion model on both CPU architectures—and can identify rather than conceal the pages it cannot recover.

## Artifacts

- [x86-64 runner report ZIP](https://github.com/pirateal/MatrixFlow/actions/runs/52559744227/artifacts/18161905542)
- [ARM64 runner report ZIP](https://github.com/pirateal/MatrixFlow/actions/runs/52559744227/artifacts/18161460714)
- [GitHub Actions run #52559744227 — base channel](https://github.com/pirateal/MatrixFlow/actions/runs/52559744227)
- [GitHub Actions run #52562732684 — spatial channel / x86 / ARM / cross-arch](https://github.com/pirateal/MatrixFlow/actions/runs/52562732684)
- [x86 spatial runner report ZIP](https://github.com/pirateal/MatrixFlow/actions/runs/52562732684/artifacts/18162687227)
- [ARM64 spatial runner report ZIP](https://github.com/pirateal/MatrixFlow/actions/runs/52562732684/artifacts/18162106991)
- [Architecture proposal](MATRIXFLOW_VOLUME_HOLOGRAPHIC_STORAGE_ARCHITECTURE.md)

## 11. PSK density, full-volume capacity and robustness — run #52569703267

The density experiment kept the page geometry fixed and changed only the number of bits carried by each complex PSK symbol. A 2×2 detector cell still represents one symbol. BPSK carries one bit, QPSK two, and 8-PSK three. SECDED(13,8), the interleaver, phase registration and the calibrated inverse blur were held in the channel.

The 64-page full-volume file sizes are therefore 16 KiB, 32 KiB and 48 KiB for 1×, 2× and 3×. These are logical payload bytes in this simulator's fixed page format, not a physical medium density claim.

### Clean geometry: all three densities reconstruct exactly

| Modulation | Relative density | Full 64-page file | Exact pages | File SHA exact |
|---|---:|---:|---:|---|
| BPSK | 1× | 16,384 bytes | 64/64 | Yes |
| QPSK | 2× | 32,768 bytes | 64/64 | Yes |
| 8-PSK | 3× | 49,152 bytes | 64/64 | Yes |

The same results were obtained on x86-64 and ARM64, with zero raw coded-bit errors and zero uncorrectable codewords. This confirms that the 3× symbol mapping is viable in the clean synthetic channel.

### Mild spatial impairment: 2× remains exact; 3× degrades

| Modulation | File size (30-page test) | Exact pages | Raw coded-bit errors | Uncorrectable codewords | File SHA exact |
|---|---:|---:|---:|---:|---|
| BPSK (1×) | 7,680 bytes | 30/30 | 0 | 0 | Yes |
| QPSK (2×) | 7,680 bytes | 15/15 | 0 | 0 | Yes |
| 8-PSK (3×) | 7,680 bytes | 2/10 | 787 | 35 | No |

At full 64-page depth under the same mild profile:

| Modulation | File size | Exact pages | Raw coded-bit errors | Uncorrectable codewords | File SHA exact |
|---|---:|---:|---:|---:|---|
| BPSK (1×) | 16,384 bytes | 64/64 | 0 | 0 | Yes |
| QPSK (2×) | 32,768 bytes | 64/64 | 0 | 0 | Yes |
| 8-PSK (3×) | 49,152 bytes | 13/64 | 5,154 | 324 | No |

The detector-noise sweep from sigma 0.00 to 0.30 did not restore 3× file integrity: it remained 2/10 exact pages throughout. That indicates the remaining 8-PSK weakness is not simply additive detector noise; constellation separation under phase/registration/blur residuals is the likely dominant sensitivity in this synthetic model.

### Architecture agreement and interpretation

x86-64 and ARM64 produced identical page outcomes, error counts, file hashes and capacity results. Timing is exploratory only. The result supports a useful distinction:
- **2× density is currently robust** in this mildly impaired channel.
- **3× density is demonstrated in clean geometry**, but is not yet robust to the current mild spatial profile.
- More robust 3× operation likely needs better phase tracking / symbol soft decisions or a more separated coding/modulation design.

This is a real measured density experiment inside the digital model. It does not establish physical holographic storage density, since diffraction efficiency, medium dynamic range, optical SNR and material cross-talk are not simulated.

### Density artifacts

- [x86-64 density and reconstructed-file artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52569703267/artifacts/18164523302)
- [ARM64 density and reconstructed-file artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52569703267/artifacts/18166581010)
- [GitHub Actions run #52569703267 — density, capacity and noise sweep](https://github.com/pirateal/MatrixFlow/actions/runs/52569703267)
