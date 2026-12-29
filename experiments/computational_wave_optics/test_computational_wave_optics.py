#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from computational_wave_optics import (
    fragment_reconstruction,
    beam_steering_measurement,
    holographic_lens,
    mach_zehnder_outputs,
    make_object_field,
    matched_filter_score,
    normalized_field_error,
    propagate,
    record_intensity,
    reconstruct_four_phase,
    reconstruct_single_intensity_twin,
    reference_wave,
)


def test_four_phase_recovers_complex_object_and_removes_twin() -> None:
    n, wavelength, spacing = 64, 532e-9, 8e-6
    obj = make_object_field(n)
    ref = reference_wave(n, spacing, wavelength, angle_x_deg=2.0)
    shots = tuple(record_intensity(obj, ref * np.exp(1j * p))
                  for p in (0, np.pi / 2, np.pi, 3 * np.pi / 2))
    recovered = reconstruct_four_phase(shots, ref)
    one_shot = reconstruct_single_intensity_twin(obj, ref)
    assert normalized_field_error(recovered, obj) < 1e-12
    assert normalized_field_error(one_shot, obj) > 0.5


def test_propagation_preserves_energy_for_bandlimited_field() -> None:
    n, wavelength, spacing = 64, 532e-9, 8e-6
    y, x = np.mgrid[-n//2:n//2, -n//2:n//2]
    field = np.exp(-(x*x + y*y) / (2 * 8.0**2)).astype(np.complex128)
    moved = propagate(field, wavelength, spacing, 0.01)
    relative = abs(np.sum(abs(moved)**2) - np.sum(abs(field)**2)) / np.sum(abs(field)**2)
    assert relative < 1e-10


def test_hologram_fragment_reconstructs_full_scene_with_lower_fidelity() -> None:
    n, wavelength, spacing, distance = 64, 532e-9, 8e-6, 0.006
    scene = make_object_field(n)
    hologram_plane = propagate(scene, wavelength, spacing, distance)
    ref = reference_wave(n, spacing, wavelength)
    full, full_fidelity = fragment_reconstruction(
        hologram_plane, ref, 1.0, wavelength, spacing, distance, scene)
    half, half_fidelity = fragment_reconstruction(
        hologram_plane, ref, 0.5, wavelength, spacing, distance, scene)
    assert full_fidelity > 0.999999
    assert np.count_nonzero(np.abs(half) > 1e-12) > np.count_nonzero(np.abs(scene) > 1e-12)
    assert half_fidelity < full_fidelity


def test_phase_lens_changes_propagated_field_and_correlation_selects_match() -> None:
    n, wavelength, spacing = 64, 532e-9, 8e-6
    lens = holographic_lens(n, spacing, wavelength, 0.02)
    out = propagate(np.ones((n,n), dtype=np.complex128) * lens, wavelength, spacing, 0.02)
    assert np.isfinite(out).all()
    obj = make_object_field(n)
    assert matched_filter_score(obj, obj) > 0.999999
    assert matched_filter_score(obj, np.roll(obj, 17, axis=1)) < 0.8




def test_mach_zehnder_routes_power_by_arm_phase() -> None:
    p0 = mach_zehnder_outputs(0.0)
    p90 = mach_zehnder_outputs(np.pi / 2)
    p180 = mach_zehnder_outputs(np.pi)
    assert np.allclose(p0, (1.0, 0.0), atol=1e-12)
    assert np.allclose(p90, (0.5, 0.5), atol=1e-12)
    assert np.allclose(p180, (0.0, 1.0), atol=1e-12)
    assert all(abs(sum(p) - 1.0) < 1e-12 for p in (p0, p90, p180))


def test_phase_hologram_steers_a_propagating_beam() -> None:
    result = beam_steering_measurement(128, 532e-9, 8e-6, 0.020, 0.20)
    assert abs(result["centroid_error_m"]) < 2.0 * 8e-6, result

if __name__ == "__main__":
    test_four_phase_recovers_complex_object_and_removes_twin()
    test_propagation_preserves_energy_for_bandlimited_field()
    test_hologram_fragment_reconstructs_full_scene_with_lower_fidelity()
    test_phase_lens_changes_propagated_field_and_correlation_selects_match()
    test_mach_zehnder_routes_power_by_arm_phase()
    test_phase_hologram_steers_a_propagating_beam()
    print("Computational wave-optics tests passed.")
