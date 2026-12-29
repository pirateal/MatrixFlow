# MatrixFlow multi-plane diffractive network

A CPU/NumPy experiment for a programmable scalar-wave network. Three incident wavefronts traverse two independently programmable phase masks separated by propagation gaps. Three detector regions score the output channels. A deterministic SPSA optimizer searches the phase masks against a routing objective.

## Run

```bash
python -m pip install numpy==2.2.6
python experiments/multiplane_diffractive_network/test_multiplane_diffractive_network.py
python experiments/multiplane_diffractive_network/multiplane_diffractive_network.py --output-dir multiplane-results
```

The report compares an untrained zero-phase baseline, the best optimized masks, 3-bit phase quantization, and quantization plus a 0.04-radian random phase perturbation. It records detector scores, cross-entropy and routing accuracy rather than assuming that optimization succeeded.

## Model boundaries

This is a sampled scalar complex-field model with angular-spectrum propagation. It is not a vector Maxwell solver, physical optical bench, fabricated hologram, nonlinear optical material, or measured hardware. The phase masks are ideal programmable arrays. The detector/optimizer feedback is electronic software feedback, not an optical nonlinearity. Results are numerical and must not be interpreted as physical device performance.
