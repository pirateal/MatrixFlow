# MatrixFlow Projection Intelligence Lab — PIL-001

Status: initial CPU-only research experiment.

## Research question

Can an information field made from multidimensional complex phase codes store relationships compactly, retrieve them through correlation, and feed one retrieved result into a later query?

This is a computational experiment inspired by coherent wave operations and photonic information processing. It does not simulate photons, a physical optical bench, or a fabricated photonic device.

## Projection model

Each information code is a complex tensor whose multidimensional Fourier spectrum has unit magnitude.

- **Projection/code:** map a random phase spectrum into a 2D, 3D, 4D or 6D field with an inverse FFT.
- **Binding:** circular convolution, implemented as multiplication in the Fourier domain.
- **Bundling:** superimpose several bound key/value fields into one trace.
- **Unbinding:** multiply the trace spectrum by the conjugate query spectrum, then transform back.
- **Readout:** choose the closest known candidate by normalized complex correlation magnitude.
- **Feedback:** decode the first relation result and use that decoded entity as the subject of the next relation query.

The four tensor shapes each contain 256 complex samples:

| Projection rank | Shape | Samples |
|---|---:|---:|
| 2D | 16 × 16 | 256 |
| 3D | 8 × 8 × 4 | 256 |
| 4D | 4 × 4 × 4 × 4 | 256 |
| 6D | 4 × 4 × 2 × 2 × 2 × 2 | 256 |

Holding the sample count constant matters: this compares tensor topology, not extra storage capacity.

## Baselines and measurements

The first baseline is a dense complex outer-product associative matrix. It stores a D × D matrix, while the phase-coded superposition stores one D-element field. Both use the same candidate codebook for nearest-neighbour decoding; the reported association-core byte count excludes that shared codebook.

Each topology is tested at 8, 16, 32 and 64 stored key/value pairs. Reports include:

- exact-cue top-1 recall;
- build and query wall time;
- association-core bytes;
- recall with complex noise at sigma 0.25 and 0.50;
- raw noisy cue versus a phase-only Fourier projection of the noisy cue;
- two-hop relation chaining, where the first decoded entity becomes the next query;
- comparison with the dense associative matrix.

The dense matrix is a larger memory baseline, not a like-for-like memory-budget comparison. It is expected to retain more information because it stores D × D weights.

## Hypercluster execution

The GitHub Actions workflow launches four independent CPU jobs:

- two Ubuntu x86-64 jobs;
- two Ubuntu ARM64 jobs;
- each architecture runs the same two deterministic shard seeds;
- each worker uploads a JSON report;
- an aggregation job checks x86/ARM agreement and produces JSON and Markdown summary reports.

This is distributed batch execution coordinated by GitHub Actions artifacts. It is not a shared-memory machine or a live optical system. The workflow installs NumPy only and does not install or invoke CUDA, PyTorch or GPU libraries.

## Run locally

~~~bash
python -m pip install numpy==2.2.6
python experiments/projection_intelligence/test_projection_field_lab.py
python experiments/projection_intelligence/projection_field_lab.py --shard-index 0 --arch x86_64 --output-dir projection-results
python experiments/projection_intelligence/projection_field_lab.py --shard-index 1 --arch x86_64 --output-dir projection-results
python experiments/projection_intelligence/aggregate_reports.py --input-dir projection-results --output-dir projection-summary
~~~

## Interpretation boundaries

A successful retrieval test demonstrates properties of this chosen numerical encoding and decoder. It does not demonstrate general reasoning, consciousness, or a new physical computing substrate.

The next research steps should be driven by results:

1. Sweep phase precision, code dimension and superposition load.
2. Measure whether phase-only projection improves noisy recall or merely changes the error profile.
3. Add controlled contradictory and incomplete facts, then test whether feedback can resolve them reliably.
4. Compare cache-blocked CPU kernels and distributed tile sizes.
5. Only after numerical validation, consider a physical optical analogue with a clearly specified input, mask, propagation and detector model.

## Related MatrixFlow work

This lab complements the earlier [computational wave-optics experiment](https://github.com/pirateal/MatrixFlow/tree/matrixflow-computational-wave-optics-v1/experiments/computational_wave_optics), which tested scalar angular-spectrum propagation, phase-shifting holography, interferometer routing, beam steering and multi-plane diffractive networks on x86-64 and ARM64.
