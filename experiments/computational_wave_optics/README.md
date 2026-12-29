# MatrixFlow Computational Wave Optics Lab

This experiment adds a sampled complex-wave model alongside the existing virtual volume channel. It does not replace the earlier density tests.

## Implemented concepts

- **Scalar angular-spectrum propagation:** wavelength, pixel pitch and propagation distance explicitly determine the transfer function. This is a sampled scalar-wave approximation, not a full vector Maxwell solver.
- **Interference recording:** object and reference complex fields form an intensity hologram.
- **Twin-image removal:** four phase-shifted intensity captures (0°, 90°, 180°, 270°) recover the complex object field. A one-shot reconstruction retains the conjugate/twin contribution.
- **Fragment reconstruction:** propagate a 2D object field to the hologram plane, crop the recording aperture, recover the field from four phase captures, and back-propagate to the object plane. A fragment still reconstructs a scene across the sampled plane, but fidelity degrades with aperture area. This does not yet model viewpoint-dependent parallax.
- **Holographic optical element:** a phase-only thin lens is encoded as a mask; propagation transforms an incident plane wave.
- **Optical correlation analogue:** a matched-filter inner product compares a query field against a stored complex template.
- **Interferometer routing:** a balanced Mach-Zehnder model moves output power between ports as the phase in one arm changes.
- **Beam steering:** a phase-ramp holographic optical element deflects a new incident beam and its output centroid is measured.

## Why this matters to MatrixFlow

The propagation kernel is a global linear transform: every output sample depends on many input samples. The phase mask is a programmable coefficient field. The hologram/reference pair provides an input/output encoding, while a detector or an electronic feedback path would provide the nonlinearity and control needed for general computation. This is a software experiment on CPU arrays; later it can be mapped to GPU FFTs or MatrixFlow tiled/cache-local operators.

## Reproduce

```bash
python -m pip install numpy==2.2.6
python experiments/computational_wave_optics/test_computational_wave_optics.py
python experiments/computational_wave_optics/computational_wave_optics.py --output-dir wave-results
```

GitHub Actions validates Ubuntu x86-64 and ARM64 and compares deterministic outputs. See the [measured results and artifact links](../../docs/storage/MATRIXFLOW_COMPUTATIONAL_WAVE_OPTICS_RESULTS_2026-12-30.md).

## Limits

No physical holographic plate, laser, microscope, interferometer or nonlinear material is modelled. The phase lens is an ideal scalar diffractive element. The fragment experiment uses a 2D scalar object field and a cropped recording aperture; it does not yet model a full 3D object, depth parallax or angular viewing zones. The numerical model must pass its own tests before being used to infer physical device performance.
