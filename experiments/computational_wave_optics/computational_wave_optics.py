#!/usr/bin/env python3
"""Scalar computational holography and diffractive-optics experiments.

This is a sampled complex-field model (not a Maxwell/material/laser simulator).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np


def coordinates(n: int, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    axis = (np.arange(n, dtype=np.float64) - n // 2) * spacing
    return np.meshgrid(axis, axis, indexing="xy")


def reference_wave(n: int, spacing: float, wavelength: float,
                   angle_x_deg: float = 2.0, angle_y_deg: float = 0.0,
                   phase: float = 0.0) -> np.ndarray:
    x, y = coordinates(n, spacing)
    k = 2.0 * np.pi / wavelength
    ax, ay = np.deg2rad(angle_x_deg), np.deg2rad(angle_y_deg)
    return np.exp(1j * (k * (np.sin(ax) * x + np.sin(ay) * y) + phase))


def propagate(field: np.ndarray, wavelength: float, spacing: float,
              distance: float) -> np.ndarray:
    """Angular-spectrum propagation, retaining propagating spatial frequencies."""
    field = np.asarray(field, dtype=np.complex128)
    if field.ndim != 2 or field.shape[0] != field.shape[1]:
        raise ValueError("field must be a square 2-D array")
    if wavelength <= 0 or spacing <= 0:
        raise ValueError("wavelength and spacing must be positive")
    n = field.shape[0]
    fx = np.fft.fftfreq(n, d=spacing)
    fy = np.fft.fftfreq(n, d=spacing)
    FX, FY = np.meshgrid(fx, fy, indexing="xy")
    q = 1.0 / wavelength**2 - FX**2 - FY**2
    kz = 2.0 * np.pi * np.sqrt(np.maximum(q, 0.0))
    transfer = np.exp(1j * distance * kz)
    transfer[q < 0] = 0.0
    return np.fft.ifft2(np.fft.fft2(field) * transfer)


def make_object_field(n: int = 128) -> np.ndarray:
    """Deterministic multi-feature complex object field."""
    x, y = coordinates(n, 1.0 / n)
    amplitude = np.zeros((n, n), dtype=np.float64)
    features = [
        (-0.22, -0.18, 0.105, 1.00),
        (0.20, -0.12, 0.075, 0.78),
        (-0.06, 0.22, 0.115, 0.90),
        (0.27, 0.25, 0.045, 0.65),
    ]
    for cx, cy, radius, value in features:
        amplitude += value * (((x - cx) ** 2 + (y - cy) ** 2) <= radius**2)
    phase = 0.7 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y)
    return amplitude * np.exp(1j * phase)


def record_intensity(object_wave: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.abs(object_wave + reference) ** 2


def reconstruct_four_phase(intensities: tuple[np.ndarray, ...],
                            reference: np.ndarray) -> np.ndarray:
    """Recover complex object field from 0, 90, 180 and 270 degree captures."""
    if len(intensities) != 4:
        raise ValueError("four phase-shifted intensity captures are required")
    i0, i90, i180, i270 = (np.asarray(i, dtype=np.float64) for i in intensities)
    cross = ((i0 - i180) + 1j * (i90 - i270)) / 4.0
    return cross / np.conj(reference)


def reconstruct_single_intensity_twin(object_wave: np.ndarray,
                                      reference: np.ndarray) -> np.ndarray:
    """One-shot demodulation retaining the conjugate/twin term."""
    hologram = record_intensity(object_wave, reference)
    return (hologram - np.abs(reference) ** 2) * reference / 2.0


def normalized_field_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(actual - expected) / (np.linalg.norm(expected) + 1e-15))


def intensity_fidelity(actual: np.ndarray, expected: np.ndarray) -> float:
    a, b = np.abs(actual) ** 2, np.abs(expected) ** 2
    denom = np.linalg.norm(b) + 1e-15
    return float(1.0 - np.linalg.norm(a - b) / denom)


def fragment_reconstruction(object_wave: np.ndarray, reference: np.ndarray,
                            fraction: float, wavelength: float, spacing: float,
                            object_distance: float,
                            expected_object_plane: np.ndarray) -> tuple[np.ndarray, float]:
    """Reconstruct the object plane from a centred fragment of the hologram aperture."""
    if not 0 < fraction <= 1:
        raise ValueError("fragment fraction must be in (0,1]")
    n = object_wave.shape[0]
    width = max(1, int(round(n * np.sqrt(fraction))))
    start = (n - width) // 2
    mask = np.zeros((n, n), dtype=np.float64)
    mask[start:start + width, start:start + width] = 1.0
    captures = tuple(
        record_intensity(object_wave, reference * np.exp(1j * phase)) * mask
        for phase in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)
    )
    # Outside the fragment, zeroing all four captures yields zero recovered field.
    recovered_hologram_plane = reconstruct_four_phase(captures, reference)
    reconstructed_object_plane = propagate(
        recovered_hologram_plane, wavelength, spacing, -object_distance)
    return reconstructed_object_plane, intensity_fidelity(
        reconstructed_object_plane, expected_object_plane)


def holographic_lens(n: int, spacing: float, wavelength: float,
                     focal_length: float) -> np.ndarray:
    """Thin phase-only diffractive lens / holographic optical element."""
    x, y = coordinates(n, spacing)
    k = 2.0 * np.pi / wavelength
    return np.exp(-1j * k * (x * x + y * y) / (2.0 * focal_length))


def mach_zehnder_outputs(phase_difference_rad: float) -> tuple[float, float]:
    """Ideal balanced two-arm interferometer using two 50/50 beam splitters."""
    splitter = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    input_ports = np.array([1.0, 0.0], dtype=np.complex128)
    arms = splitter @ input_ports
    arms[1] *= np.exp(1j * phase_difference_rad)
    output_ports = splitter @ arms
    powers = np.abs(output_ports) ** 2
    return float(powers[0]), float(powers[1])


def phase_grating_mask(n: int, spacing: float, wavelength: float,
                       steering_angle_deg: float) -> np.ndarray:
    """A phase-ramp holographic optical element that steers an incident beam."""
    x, _ = coordinates(n, spacing)
    k = 2.0 * np.pi / wavelength
    return np.exp(1j * k * np.sin(np.deg2rad(steering_angle_deg)) * x)


def beam_steering_measurement(n: int, wavelength: float, spacing: float,
                              distance: float, angle_deg: float) -> dict:
    x, y = coordinates(n, spacing)
    waist = n * spacing * 0.08
    incident = np.exp(-(x*x + y*y) / (2.0 * waist*waist))
    mask = phase_grating_mask(n, spacing, wavelength, angle_deg)
    output = propagate(incident * mask, wavelength, spacing, distance)
    intensity = np.abs(output) ** 2
    centroid = float(np.sum(x * intensity) / (np.sum(intensity) + 1e-15))
    return {
        "steering_angle_deg": angle_deg,
        "measured_centroid_x_m": centroid,
        "paraxial_expected_centroid_x_m": float(distance * np.tan(np.deg2rad(angle_deg))),
        "centroid_error_m": float(centroid - distance * np.tan(np.deg2rad(angle_deg))),
    }


def matched_filter_score(query: np.ndarray, stored_template: np.ndarray) -> float:
    """Complex optical-correlation analogue; normalized matched-filter magnitude."""
    q = np.asarray(query, dtype=np.complex128).ravel()
    t = np.asarray(stored_template, dtype=np.complex128).ravel()
    if q.shape != t.shape:
        raise ValueError("query and template shapes must match")
    denom = np.linalg.norm(q) * np.linalg.norm(t) + 1e-15
    return float(abs(np.vdot(t, q)) / denom)


def run_benchmark(output: Path) -> dict:
    n, wavelength, spacing, z = 128, 532e-9, 8e-6, 0.012
    started = time.perf_counter()
    object_plane = make_object_field(n)
    object_distance = 0.006
    obj = propagate(object_plane, wavelength, spacing, object_distance)
    ref = reference_wave(n, spacing, wavelength, angle_x_deg=2.0)
    phase_shots = tuple(
        record_intensity(obj, ref * np.exp(1j * phase))
        for phase in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)
    )
    recovered = reconstruct_four_phase(phase_shots, ref)
    one_shot = reconstruct_single_intensity_twin(obj, ref)
    one_shot_propagated = propagate(one_shot, wavelength, spacing, z)
    full_propagated = propagate(obj, wavelength, spacing, z)

    fragments = []
    for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
        fragment, fidelity = fragment_reconstruction(
            obj, ref, fraction, wavelength, spacing, object_distance, object_plane)
        fragments.append({
            "area_fraction": fraction,
            "linear_width_fraction": float(np.sqrt(fraction)),
            "reconstruction_fidelity": fidelity,
            "reconstructed_object_plane_nonzero_samples": int(np.count_nonzero(np.abs(fragment) > 1e-12)),
            "nonzero_samples": int(np.count_nonzero(np.abs(fragment) > 1e-12)),
        })

    # A phase-only lens is an encoded optical element; propagation is the operation.
    lens_f = 0.020
    lens = holographic_lens(n, spacing, wavelength, lens_f)
    plane_wave = np.ones((n, n), dtype=np.complex128)
    focus = propagate(plane_wave * lens, wavelength, spacing, lens_f)
    center = np.abs(focus[n // 2 - 2:n // 2 + 2, n // 2 - 2:n // 2 + 2]) ** 2
    total_energy = float(np.sum(np.abs(focus) ** 2))
    focus_concentration = float(np.sum(center) / (total_energy + 1e-15))

    score_self = matched_filter_score(obj, obj)
    score_other = matched_filter_score(obj, np.roll(obj, 19, axis=1))
    interferometer = {
        str(phase): list(mach_zehnder_outputs(phase))
        for phase in (0.0, np.pi / 2, np.pi)
    }
    steering = beam_steering_measurement(n, wavelength, spacing, 0.020, 0.20)
    report = {
        "schema": "matrixflow-computational-wave-optics-v1",
        "environment": {"machine": platform.machine(), "python": sys.version.split()[0],
                        "numpy": np.__version__},
        "sampling": {"shape": [n, n], "wavelength_m": wavelength,
                     "pixel_spacing_m": spacing, "propagation_distance_m": z,
                     "object_to_hologram_distance_m": object_distance,
                     "reference_angle_deg": 2.0},
        "phase_shifting": {
            "captures": 4,
            "field_relative_error": normalized_field_error(recovered, obj),
            "single_capture_twin_field_error": normalized_field_error(one_shot, obj),
            "single_capture_propagated_field_energy": float(np.sum(np.abs(one_shot_propagated) ** 2)),
            "four_phase_propagated_field_energy": float(np.sum(np.abs(full_propagated) ** 2)),
        },
        "fragment_reconstruction": fragments,
        "diffractive_optical_element": {
            "element": "thin phase-only lens",
            "focal_length_m": lens_f,
            "on_axis_4x4_energy_fraction": focus_concentration,
        },
        "interferometer": {
            "type": "ideal balanced Mach-Zehnder with two 50/50 splitters",
            "output_power_by_phase_rad": interferometer,
            "total_power_by_phase": {key: sum(value) for key, value in interferometer.items()},
        },
        "beam_steering": steering,
        "correlation": {"matching_score": score_self, "shifted_nonmatch_score": score_other},
        "elapsed_seconds": time.perf_counter() - started,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "wave-optics-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("wave-optics-results"))
    args = parser.parse_args()
    run_benchmark(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
