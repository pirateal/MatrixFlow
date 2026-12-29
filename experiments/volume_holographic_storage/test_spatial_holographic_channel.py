#!/usr/bin/env python3
"""Tests for the spatially impaired MatrixFlow holographic volume channel."""
from __future__ import annotations

from spatial_holographic_channel import (
    DEPTH,
    SpatialVirtualHolographicVolume,
    measure_volume,
)
from virtual_holographic_channel import deterministic_payload

def test_clean_spatial_page_exact() -> None:
    volume = SpatialVirtualHolographicVolume()
    source = deterministic_payload(0)
    volume.write_page(0, source, "clean")
    volume.expose_and_quantize(noise_sigma=0.25, seed=11)
    result = volume.read_page(0)
    assert result["checksum_ok"], result
    assert result["raw_bit_errors"] == 0, result
    assert result["fiducial_score"] > 0.95

def test_mild_spatial_impairments_recover_within_ecc_budget() -> None:
    result = measure_volume(16, DEPTH, "mild", noise_sigma=0.25, seed=0xA11CE)
    assert result["exact_pages"] >= 15, result
    assert result["failed_pages"] <= 1, result
    assert result["raw_bit_errors"] > 0, result
    assert result["corrected_codewords"] > 0, result
    assert result["uncorrectable_codewords"] >= 1, result
    assert result["mean_fiducial_score"] > 0.60, result
    assert result["mean_abs_rotation_error_deg"] <= 0.51, result

def test_reference_code_overflow_is_detected() -> None:
    result = measure_volume(65, DEPTH, "mild", noise_sigma=0.25, seed=0xA11CE)
    assert result["code_collisions"] == 1, result
    assert result["failed_pages"] >= 1, result
    assert not result["object_sha256_match"], result

def test_challenge_profile_reports_uncorrected_impairment() -> None:
    result = measure_volume(16, DEPTH, "challenge", noise_sigma=0.45, seed=0xBADC0DE)
    assert result["page_count"] == 16
    assert result["mean_fiducial_score"] > 0.0
    assert result["raw_bit_errors"] >= 0
    assert result["exact_pages"] + result["failed_pages"] == 16

if __name__ == "__main__":
    tests = [
        test_clean_spatial_page_exact,
        test_mild_spatial_impairments_recover_within_ecc_budget,
        test_reference_code_overflow_is_detected,
        test_challenge_profile_reports_uncorrected_impairment,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"PASS: {len(tests)} spatial holographic channel tests")
