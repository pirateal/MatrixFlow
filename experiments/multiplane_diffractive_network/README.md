# Multi-plane diffractive network

Twelve training incident scalar complex wavefronts are mapped into three detector classes (four inputs per class), then nine intermediate-angle wavefronts are evaluated as held-out inputs through two or three programmable phase masks, with angular-spectrum propagation between masks and to three detector regions. The optimizer must learn a six-input/three-output mapping rather than a one-to-one three-input routing toy. A deterministic SPSA optimizer learns masks to route each input toward its corresponding detector.

The benchmark compares zero-phase baseline and optimized performance, then evaluates generalization on six held-out intermediate incidence angles, then sweeps 1-, 2-, 3- and 4-bit phase quantization with phase perturbations of 0.02, 0.04, 0.08 and 0.16 radians. Each noisy condition uses 24 independent random phase-error realizations and reports mean, standard deviation, and min/max routing accuracy.

Run:
```bash
python -m pip install numpy==2.2.6
python experiments/multiplane_diffractive_network/test_multiplane_diffractive_network.py
python experiments/multiplane_diffractive_network/multiplane_diffractive_network.py --output-dir multiplane-results
```

Metrics include cross-entropy, routing accuracy, target detector share and per-detector scores. This is a sampled scalar complex-field simulation, not a vector Maxwell solver, physical optical bench, fabricated phase plate, nonlinear optical material, or measured hardware. Optimization feedback is software controlled.
