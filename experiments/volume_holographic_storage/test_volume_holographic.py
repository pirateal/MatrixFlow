#!/usr/bin/env python3
"""Functional tests for the MatrixFlow virtual holographic page channel."""
from __future__ import annotations

from matrixflow_holo_controller import (
    encode_holo_address, decode_holo_address, self_test,
)
from virtual_holographic_channel import (
    DEPTH, PAYLOAD_BYTES, VirtualHolographicVolume,
    deterministic_payload, encode_secded_13_8, decode_secded_13_8,
    run_ecc_fault_injection,
)

def test_fp4_controller_and_address_map() -> None:
    report = self_test()
    assert report["result"] == "PASS"
    assert decode_holo_address(encode_holo_address(0xABCD)) == 0xABCD

def test_secded_corrects_one_bit_per_codeword() -> None:
    source = deterministic_payload(71)
    coded = encode_secded_13_8(source)
    damaged = coded.copy()
    for word in range(PAYLOAD_BYTES):
        damaged[word * 13 + (word % 13)] ^= 1
    restored, stats = decode_secded_13_8(damaged)
    assert restored == source
    assert stats["corrected_codewords"] == PAYLOAD_BYTES
    assert stats["uncorrectable_codewords"] == 0

def test_secded_detects_two_bit_error() -> None:
    source = deterministic_payload(72)
    damaged = encode_secded_13_8(source)
    damaged[0] ^= 1
    damaged[1] ^= 1
    _, stats = decode_secded_13_8(damaged)
    assert stats["detected_double_error_codewords"] == 1

def test_single_page_exact_round_trip() -> None:
    source = deterministic_payload(0)
    volume = VirtualHolographicVolume()
    volume.write_page(0, source)
    volume.expose_and_quantize(noise_sigma=0.25, seed=4)
    result = volume.read_page(0)
    assert result["checksum_ok"]
    assert result["raw_bit_errors"] == 0

def test_multiplexed_pages_exact_round_trip() -> None:
    count = 16
    volume = VirtualHolographicVolume()
    for page in range(count):
        volume.write_page(page, deterministic_payload(page))
    volume.expose_and_quantize(noise_sigma=0.25, seed=5)
    reads = [volume.read_page(page) for page in range(count)]
    assert all(item["checksum_ok"] for item in reads)
    assert all(item["raw_bit_errors"] == 0 for item in reads)
    assert len({item["frequency_code"] for item in reads}) == count

def test_reference_calibration_recovers_detuned_pages() -> None:
    volume = VirtualHolographicVolume()
    for page in range(16):
        volume.write_page(page, deterministic_payload(page))
    volume.expose_and_quantize(noise_sigma=0.25, seed=6)
    for page in (2, 7, 13):
        result = volume.calibrate_read(page, physical_detune=0.20)
        assert result["checksum_ok"]
        assert abs(result["residual_detune_bins"]) <= 0.0251

def test_reference_code_capacity_is_finite() -> None:
    volume = VirtualHolographicVolume(depth=DEPTH)
    for page in range(DEPTH + 1):
        volume.write_page(page, deterministic_payload(page))
    volume.expose_and_quantize(noise_sigma=0.0, seed=7)
    reads = [volume.read_page(page) for page in (0, DEPTH)]
    assert volume.pages[0]["code"] == volume.pages[DEPTH]["code"]
    assert not all(item["checksum_ok"] for item in reads)

def test_ecc_fault_injection_report() -> None:
    assert run_ecc_fault_injection()["result"] == "PASS"

if __name__ == "__main__":
    tests = [
        test_fp4_controller_and_address_map,
        test_secded_corrects_one_bit_per_codeword,
        test_secded_detects_two_bit_error,
        test_single_page_exact_round_trip,
        test_multiplexed_pages_exact_round_trip,
        test_reference_calibration_recovers_detuned_pages,
        test_reference_code_capacity_is_finite,
        test_ecc_fault_injection_report,
    ]
    for test_fn in tests:
        test_fn()
        print(f"PASS: {test_fn.__name__}")
    print(f"PASS: {len(tests)} holographic channel tests")
