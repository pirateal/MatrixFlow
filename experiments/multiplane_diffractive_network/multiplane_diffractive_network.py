#!/usr/bin/env python3
"""Two-plane phase-only diffractive network; scalar sampled-wave simulation."""
from __future__ import annotations
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np

def propagate(field, wavelength, spacing, distance):
    n = field.shape[0]
    f = np.fft.fftfreq(n, d=spacing)
    fx, fy = np.meshgrid(f, f, indexing="xy")
    q = wavelength**-2 - fx**2 - fy**2
    transfer = np.exp(2j*np.pi*distance*np.sqrt(np.maximum(q, 0)))
    transfer[q < 0] = 0
    return np.fft.ifft2(np.fft.fft2(field) * transfer)

def make_inputs(n=32):
    x = (np.arange(n) - n//2) / n
    xx, yy = np.meshgrid(x, x, indexing="xy")
    # Three distinct incident wavefronts; common Gaussian aperture.
    aperture = np.exp(-(xx**2 + yy**2) / (2*0.19**2))
    angles = (-3.0, 0.0, 3.0)
    return np.asarray([
        aperture * np.exp(1j*2*np.pi*(np.sin(np.deg2rad(a))*xx*1.5e6))
        for a in angles
    ], dtype=np.complex128)

def detector_masks(n=32):
    yy, xx = np.mgrid[:n, :n]
    centers = [(n//2, n//2-8), (n//2, n//2), (n//2, n//2+8)]
    return np.asarray([((yy-y)**2 + (xx-x)**2 <= 3**2) for y,x in centers])

def forward(inputs, phases, wavelength=532e-9, spacing=8e-6, distance=0.008):
    out = []
    for field in inputs:
        u = propagate(field, wavelength, spacing, distance) * np.exp(1j*phases[0])
        u = propagate(u, wavelength, spacing, distance) * np.exp(1j*phases[1])
        out.append(propagate(u, wavelength, spacing, distance))
    return np.asarray(out)

def detector_scores(fields, masks):
    intensity = np.abs(fields)**2
    return np.einsum("sxy,dxy->sd", intensity, masks) / (masks.sum(axis=(1,2))[None,:] + 1e-15)

def objective(fields, masks):
    scores = detector_scores(fields, masks)
    # Cross entropy over detector channels, normalized for each input.
    logits = scores / (scores.max(axis=1, keepdims=True) + 1e-15)
    logits *= 8.0
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    labels = np.arange(len(fields))
    loss = float(-np.mean(np.log(probs[labels, labels] + 1e-15)))
    accuracy = float(np.mean(np.argmax(scores, axis=1) == labels))
    return loss, accuracy, scores.tolist()

def run(output: Path, iterations=160):
    t0 = time.perf_counter()
    inputs = make_inputs()
    masks = detector_masks()
    rng = np.random.default_rng(20261230)
    phases = rng.uniform(-np.pi, np.pi, size=(2,32,32))
    baseline = forward(inputs, phases*0, distance=0.008)
    base_loss, base_acc, base_scores = objective(baseline, masks)
    best = phases.copy()
    best_loss = float("inf")
    # SPSA estimates the full phase-mask gradient with two forward passes.
    # Retain the best iterate to make the reported objective monotonic.
    for step in range(iterations):
        delta = rng.choice((-1.0, 1.0), size=phases.shape)
        ck = 0.18 / ((step+1)**0.101)
        ak = 0.32 / ((step+1)**0.602)
        plus = forward(inputs, phases + ck*delta)
        minus = forward(inputs, phases - ck*delta)
        lp = objective(plus, masks)[0]
        lm = objective(minus, masks)[0]
        grad = ((lp-lm)/(2*ck)) * delta
        candidate = phases - ak*grad
        candidate_loss = objective(forward(inputs, candidate), masks)[0]
        if candidate_loss < best_loss:
            best_loss, best = candidate_loss, candidate.copy()
        phases = candidate
    trained = forward(inputs, best)
    trained_loss, trained_acc, trained_scores = objective(trained, masks)
    # 3-bit phase quantization and a fixed small phase disturbance.
    levels = 8
    quantized = np.round((best % (2*np.pi)) * levels/(2*np.pi)) * (2*np.pi/levels)
    quant_fields = forward(inputs, quantized)
    quant_loss, quant_acc, quant_scores = objective(quant_fields, masks)
    perturbed = forward(inputs, quantized + rng.normal(0, 0.04, quantized.shape))
    pert_loss, pert_acc, pert_scores = objective(perturbed, masks)
    report = {
        "schema":"matrixflow-multiplane-diffractive-network-v1",
        "environment":{"machine":platform.machine(),"python":sys.version.split()[0],"numpy":np.__version__},
        "model":{"grid":[32,32],"phase_planes":2,"propagation_gaps":3,"input_channels":3,
                 "detector_channels":3,"phase_levels_tested":8,"optimizer":"deterministic SPSA",
                 "iterations":iterations,"scalar_wave_model":True},
        "baseline":{"cross_entropy":base_loss,"routing_accuracy":base_acc,"detector_scores":base_scores},
        "optimized":{"cross_entropy":trained_loss,"routing_accuracy":trained_acc,"detector_scores":trained_scores},
        "quantized_3bit":{"cross_entropy":quant_loss,"routing_accuracy":quant_acc,"detector_scores":quant_scores},
        "quantized_plus_phase_noise_0p04_rad":{"cross_entropy":pert_loss,"routing_accuracy":pert_acc,
                                               "detector_scores":pert_scores},
        "best_loss_improved":bool(trained_loss < base_loss),
        "elapsed_seconds":time.perf_counter()-t0
    }
    output.mkdir(parents=True, exist_ok=True)
    (output/"multiplane-report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,indent=2,sort_keys=True))
    return report

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",type=Path,default=Path("multiplane-results"))
    p.add_argument("--iterations",type=int,default=160)
    a=p.parse_args()
    run(a.output_dir,a.iterations)
