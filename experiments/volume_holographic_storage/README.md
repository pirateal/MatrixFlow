# MatrixFlow Virtual Volume-Holographic Storage Lab

**Status:** digital channel experiment. This is not an optical hologram, material simulation, laser model, or physical disk.

**Latest runner validation:** [run #52559744227 — x86-64 + ARM64 + cross-architecture PASS](https://github.com/pirateal/MatrixFlow/actions/runs/52559744227). The virtual channel recovered 64/64 pages exactly; the deliberate 65th-page reference collision caused two page checksum failures. [Full measured results](../../docs/storage/MATRIXFLOW_VOLUME_HOLOGRAPHIC_STORAGE_RESULTS_2026-12-30.md).

The lab tests one narrow but important question: can a fixed virtual volume carry multiple independently addressed 2D data pages, and can a MatrixFlow-style read head recover exact bytes after reference mismatch, detector noise and coding overhead?

## Model

Each page is a 64×64 binary symbol pattern. The 256-byte payload is protected by extended Hamming SECDED (13,8), then prefixed by a 128-bit pilot pattern. The total page is padded to 4096 symbols.

A virtual volume has 64 depth samples. A page is written as a complex coherent carrier at one of 64 discrete reference-frequency codes. All page wavefronts are added into the same volume array. A read operation correlates the volume against the selected reference carrier, estimates common phase from the pilot, thresholds the symbols and runs SECDED.

This represents a **linear coherent multiplexing channel**. It is deliberately simpler than physical holography: it does not solve Maxwell's equations, model a refractive-index grating, calculate Bragg diffraction, or reproduce an SLM/laser/camera. The 64 reference codes are an abstract page-selection basis.

## Tests

- 1, 4, 8, 16, 32 and 64 pages share one fixed 64-code virtual volume.
- A 65-page run forces a reference-code collision and checks that distinct page contents are no longer independently recoverable.
- Each volume is quantized to 12 bits per real/imaginary component and receives deterministic additive complex detector noise.
- Reference readout is detuned by 0.20 code bins, then a pilot-scored calibration sweep searches for a compensating reference setting.
- SECDED unit tests inject one bit error into every codeword and a two-bit error into one codeword.
- A 4D HoloAddress maps four FP4 nibbles to a 16-bit page address.
- MatrixFlow LUT2 descriptor 0x6 (XOR) and 0xE (OR) implement FP4 address equality.
- The SystemVerilog page controller implements address compare and a four-bit page-state machine. Icarus Verilog exhaustively tests four complete 16-bit address spaces and all 256 state/event pairs.
- GitHub Actions runs on Ubuntu x86-64 and ARM64; a third job compares deterministic page hashes and control signatures.

## Capacity and losslessness

The digital address map supports 65,536 logical page identifiers (four 4-bit coordinates). The **virtual optical reference-code book has only 64 distinct codes** in this experiment. These are different limits. With 64 depth bins, page 65 must alias an earlier frequency code.

Each payload is 256 bytes, but a 4096-symbol digital page stores 3328 ECC bits, 128 pilot bits and padding. Therefore the user-data rate in this test format is 2048/4096 = 50%, before directory, duplicate copies or physical optical overhead. This is a framing/coding ratio, not a physical density.

The simulator volume uses a complex64 sample for every depth×page-pixel location. Its memory footprint is not a physical-medium capacity estimate and must not be compared directly with HDD or optical-media density.

An exact page is counted only when its recovered payload SHA-256 equals the original payload SHA-256. An object is exact only when the concatenated recovered bytes are byte-identical to the concatenated source.

## MatrixFlow boundary

The FP4 controller owns the multidimensional address representation, LUT-based address match and page-state transitions. The payload remains byte-exact binary data. The 4-bit symbols are control/address values, not lossy floating-point payload samples.

The cache is used only for ordinary CPU working buffers. The experiment records virtual array size and execution time but makes no claim that data is pinned in L1/L2/L3 or persistent in cache.

## Run locally

Install NumPy 2.2.6, then run:

    python experiments/volume_holographic_storage/test_volume_holographic.py
    python experiments/volume_holographic_storage/virtual_holographic_channel.py --output-dir holo-results --label local
    python experiments/volume_holographic_storage/validate_report.py holo-results/holo-report-local.json

Compile the RTL test with Icarus Verilog:

    iverilog -g2012 -o /tmp/mf-holo-rtl experiments/volume_holographic_storage/mf_holo_read_head.sv experiments/volume_holographic_storage/tb_mf_holo_read_head.sv
    vvp /tmp/mf-holo-rtl

## Interpretation

A pass establishes digital page multiplexing, finite reference-code capacity, pilot-assisted reference correction, SECDED behavior, deterministic x86/ARM payload recovery and the RTL controller's stated logic. It does not establish physical holographic write/read performance, volumetric density, media lifetime, laser safety, platter mechanics or a storage product.

## Next research steps

1. Sweep the virtual volume's dynamic range and codebook size.
2. Add realistic page nonuniformity, 2D translation/rotation and optical point-spread functions.
3. Compare orthogonal reference codes with angle/shift codebooks that have measurable cross-correlation.
4. Add a soft-decision decoder such as LDPC and compare ECC overhead versus recovered-page rate.
5. Move to a single static optical coupon and SLM/DMD only when an actual safe optics bench and suitable recording medium are available.


## Spatial channel follow-on: page registration and optical tolerance

**Latest runner evidence:** [run #52562732684 — x86-64 + ARM64 + cross-architecture PASS](https://github.com/pirateal/MatrixFlow/actions/runs/52562732684). The spatial results are recorded in [the full results ledger](../../docs/storage/MATRIXFLOW_VOLUME_HOLOGRAPHIC_STORAGE_RESULTS_2026-12-30.md#spatial-impairment-and-oversampled-page-experiment).

The next channel model adds the image-plane impairments a page-camera reader would have to tolerate:
- page translation and rotation;
- a separable blur kernel;
- nonuniform illumination and low-order phase ramps;
- finite 12-bit component quantization and additive detector noise.

The first one-pixel-per-bit page format proved too sensitive to spatial resampling. The current page format uses a **160×160 detector grid** with four page-specific 16×16 corner fiducials, 128 distributed pilot symbols, and **2×2 detector samples per pilot/ECC symbol**. The reader searches a bounded grid of angle and translation corrections using the fiducials, then estimates phase and illumination planes from the pilot cells. It averages each 2×2 detector cell before deciding its symbol.

This is an explicit density-versus-tolerance trade. It does not add payload bytes; it spends more detector area on each logical symbol and leaves a registration guard around the page.

### Spatial results at the mild profile

| Pages in the virtual volume | Exact pages | Notes |
|---:|---:|---|
| 1 | 1/1 | clean exact control |
| 8 | 7/8 | one page failed integrity check |
| 16 | 15/16 | 155 codewords corrected; one page rejected |
| 32 | 27/32 | 5 page failures |
| 64 | 54/64 | no code collision, but spatial error accumulation |
| 65 | 53/65 | one reference-code collision plus spatial failures |

A stronger 16-page challenge profile recovered 5/16 pages exactly. Uncorrectable pages remain rejected by their page checksum; the reader does not silently report them as valid data.

The x86-64 and ARM64 reports agreed on all logical page outcomes and MatrixFlow controller signatures. The virtual 160×160×64 complex64 volume consumes 13,107,200 host bytes, so this implementation is a simulation/workload model, not a compact storage representation.

The model is still not a physical holography simulation: there is no Maxwell solver, material grating, Bragg diffraction, speckle, real SLM/camera response or optical-media ageing. It is a spatially impaired coherent-baseband surrogate. The next improvement should focus on interleaving and stronger soft-decision error correction (LDPC), as well as faster fiducial registration.

## PSK density and full-volume benchmark

Run [#52569703267](https://github.com/pirateal/MatrixFlow/actions/runs/52569703267) measured 1× BPSK, 2× QPSK and 3× 8-PSK in the same fixed 2×2 detector-symbol layout. The clean-geometry control reconstructed all 64 pages exactly at all three densities: 16 KiB, 32 KiB and 48 KiB respectively. Under the mild spatial profile, BPSK and QPSK remained byte-exact across all 64 pages; 8-PSK reconstructed only 13/64 pages exactly. The 7,680-byte 3× test recovered 2/10 pages exactly. Results matched x86-64 and ARM64.

This makes 2× a strong current candidate and 3× a demonstrated clean-channel mode that still needs more phase/decision margin. This is digital-channel density, not a claim about physical optical-medium capacity. See [the detailed measured results](../../docs/storage/MATRIXFLOW_VOLUME_HOLOGRAPHIC_STORAGE_RESULTS_2026-12-30.md#11-psk-density-full-volume-capacity-and-robustness--run-52569703267).
