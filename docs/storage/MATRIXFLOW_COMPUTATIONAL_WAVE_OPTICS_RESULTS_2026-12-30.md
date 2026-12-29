# MatrixFlow Computational Wave Optics — Results (2026-12-30)

**Validation:** [GitHub Actions run #52570920338 — x86-64, ARM64 and deterministic comparison PASS](https://github.com/pirateal/MatrixFlow/actions/runs/52570920338).

This is a sampled scalar complex-wave experiment. It is not a physical hologram, a full vector Maxwell solver, a physical microscope or a material simulation.

## 1. Four-step phase-shifting holography

A 128×128 object field was propagated to the recording plane. The recorded intensity was generated with a reference wave at four phase offsets: 0°, 90°, 180° and 270°. The four measurements recover the complex object field by isolating the interference cross term.

| Measurement | x86-64 | ARM64 |
|---|---:|---:|
| Four-shot relative complex-field error | 4.32×10⁻¹⁶ | 4.31×10⁻¹⁶ |
| One-shot relative error (twin contribution retained) | 0.83515 | 0.83515 |

The four-shot recovery is effectively exact in this noiseless synthetic capture. The single-shot result has a large conjugate/twin contribution, as expected for intensity-only recording without additional separation.

## 2. Reconstructing from a fragment

The hologram plane was cropped to a centred square aperture, the complex field was recovered from four phase captures, and the result was propagated backwards to the object plane.

| Recorded aperture area | Linear width retained | Object-plane intensity fidelity |
|---:|---:|---:|
| 100% | 100% | 1.0000 |
| 50% | 70.7% | 0.8955 |
| 25% | 50% | 0.3973 |
| 12.5% | 35.4% | 0.0981 |
| 6.25% | 25% | 0.00956 |

This supports the qualitative fragment property in the model: a smaller hologram aperture can still produce a reconstruction over the full sampled object plane, but fidelity degrades quickly as the aperture shrinks. The experiment is 2D and does not yet calculate viewpoint-dependent parallax or a true 3D scene.

## 3. A holographic optical element as a computational operator

A thin phase-only lens with 20 mm focal length was encoded as a phase mask and illuminated by a plane wave. After angular-spectrum propagation to the focal distance, **84.50%** of the output energy landed in the central 4×4 sample region. The same result was measured on x86-64 and ARM64.

This demonstrates a designed phase mask changing the propagation result. It is an ideal scalar thin-lens model, not a fabricated optical element or a complete interferometer.

## 4. Optical correlation analogue

The normalized matched-filter score was:
- Identical query and stored field: 1.0000.
- Horizontally shifted non-match: 0.17517.

This is a computational correlation primitive. A physical optical correlator would encode the transform and matched filter into optical elements and detect the output plane.

## 5. Interferometer and beam-path routing

An ideal balanced Mach-Zehnder model was added with two 50/50 beam splitters and a controllable phase shift in one arm. Output power moved between the two ports while total power remained 1.0:

| Relative arm phase | Output port A | Output port B | Total |
|---:|---:|---:|---:|
| 0° | 1.0 | 0.0 | 1.0 |
| 90° | 0.5 | 0.5 | 1.0 |
| 180° | 0.0 | 1.0 | 1.0 |

This is the computational equivalent of controlling an interferometer by changing one optical path length. It demonstrates phase-controlled routing, not a physical interferometer.

A separate phase-ramp holographic optical element steered a Gaussian beam by 0.20°. After 20 mm of propagation, the measured centroid was 69.8135 µm, versus a paraxial prediction of 69.81345 µm. The centroid error was only 0.000075 µm in this ideal sampled model. This is a simple demonstration of an encoded flat optical element changing a new beam's path.

## 6. Cross-architecture result

x86-64 and ARM64 reports agreed within a strict floating-point tolerance for all physical-model parameters and deterministic metrics. Their four-phase reconstruction errors differed only in the final floating-point digits.

## Interpretation for MatrixFlow

The most interesting computation primitive is not merely storing an image. It is the propagation operator:

1. A complex field is the input state.
2. A phase mask is a programmable coefficient structure.
3. Propagation performs a global linear transformation.
4. An output plane can be measured for correlation or classification.
5. A detector plus electronic or material feedback can add nonlinear decisions and reconfiguration.

A useful next experiment is a multi-plane diffractive network: train or solve for two or three phase masks that route several input patterns to different output regions, then test noise, quantization, partial apertures and cross-architecture reproducibility. A separate branch can map the propagation kernel to cache-blocked CPU and GPU FFT implementations.

## Artifacts

- [x86-64 report](https://github.com/pirateal/MatrixFlow/actions/runs/52570920338/artifacts/18165881505)
- [ARM64 report](https://github.com/pirateal/MatrixFlow/actions/runs/52570920338/artifacts/18166755746)
- [Initial wave-optics validation #52570920338](https://github.com/pirateal/MatrixFlow/actions/runs/52570920338)
- [Interferometer and beam-steering validation #52571472465](https://github.com/pirateal/MatrixFlow/actions/runs/52571472465)
- [Final x86-64 report](https://github.com/pirateal/MatrixFlow/actions/runs/52571472465/artifacts/18165504052)
- [Final ARM64 report](https://github.com/pirateal/MatrixFlow/actions/runs/52571472465/artifacts/18164849966)
