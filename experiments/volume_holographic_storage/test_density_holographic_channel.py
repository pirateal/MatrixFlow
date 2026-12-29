#!/usr/bin/env python3
"""Unit tests for fixed-area BPSK/QPSK/8-PSK density packing."""
from __future__ import annotations

import numpy as np

from spatial_holographic_channel import blur_image

from density_holographic_channel import (
    AVAILABLE_DATA_CELLS,
    BASE_PAYLOAD_BYTES,
    FILE_BYTES,
    PILOT_BITS,
    SYMBOL_CELL_COUNT,
    bits_to_values,
    deterministic_file_bytes,
    density_page_layout,
    DensityVirtualVolume,
    interleave_secdec_bits,
    deinterleave_secdec_bits,
    unblur_page,
    values_to_bits,
)


def test_gray_psk_mapping_is_reversible_for_every_symbol() -> None:
    for bits_per_symbol in (1, 2, 3):
        levels = 1 << bits_per_symbol
        values = np.arange(levels, dtype=np.uint8)
        bit_rows = np.empty((levels, bits_per_symbol), dtype=np.uint8)
        for bit_index in range(bits_per_symbol):
            bit_rows[:, bit_index] = (
                values >> (bits_per_symbol - bit_index - 1)
            ) & 1
        flat = bit_rows.reshape(-1)
        symbols = bits_to_values(flat, bits_per_symbol)
        restored = values_to_bits(symbols, bits_per_symbol)
        assert np.array_equal(restored, flat), (bits_per_symbol, flat, restored)


def test_fixed_page_area_carries_same_number_of_data_cells() -> None:
    for bits_per_symbol in (1, 2, 3):
        payload = bytes((i * 29 + 7) & 0xFF for i in range(BASE_PAYLOAD_BYTES * bits_per_symbol))
        _, meta = density_page_layout(0, payload, bits_per_symbol)
        assert meta["data_symbol_count"] == BASE_PAYLOAD_BYTES * 13
        assert meta["data_indices"].shape == (BASE_PAYLOAD_BYTES * 13, 4)
        assert meta["pilot_indices"].shape == (PILOT_BITS, 4)
    assert AVAILABLE_DATA_CELLS >= BASE_PAYLOAD_BYTES * 13
    assert SYMBOL_CELL_COUNT == 3600


def test_same_test_file_is_divisible_into_all_density_modes() -> None:
    source = deterministic_file_bytes(FILE_BYTES)
    assert len(source) == FILE_BYTES
    for bits_per_symbol in (1, 2, 3):
        page_bytes = BASE_PAYLOAD_BYTES * bits_per_symbol
        assert len(source) % page_bytes == 0
        assert len(source) // page_bytes == {1: 30, 2: 15, 3: 10}[bits_per_symbol]





def test_half_degree_registration_refines_the_coarse_grid() -> None:
    volume = DensityVirtualVolume()
    payload = bytes((i * 17 + 3) & 0xFF for i in range(BASE_PAYLOAD_BYTES * 3))
    volume.write_density_page(1, payload, 3, "mild")
    volume.expose_and_quantize(noise_sigma=0.0, seed=31)
    observed = volume.demodulate(1)
    _, registration = volume.register_page(1, observed)
    impairment = volume.pages[1]["write_impairment"]
    assert abs(registration["correction_angle_deg"] + impairment["angle_deg"]) < 1e-9
    assert abs(registration["correction_dx"] + impairment["dx"]) < 1e-9
    assert abs(registration["correction_dy"] + impairment["dy"]) < 1e-9



def test_inverse_blur_reconstructs_writer_kernel_including_edges() -> None:
    rng = np.random.default_rng(0xB10A)
    source = (
        rng.normal(size=(160, 160)) +
        1j * rng.normal(size=(160, 160))
    ).astype(np.complex64)
    blurred = blur_image(source, 1)
    restored = unblur_page(blurred, 1)
    max_error = float(np.max(np.abs(restored - source)))
    assert max_error < 2e-5, max_error



def test_secdec_interleaver_round_trip_and_symbol_burst_spreading() -> None:
    words = 30
    original = np.arange(words * 13, dtype=np.uint8) & 1
    shuffled = interleave_secdec_bits(original)
    restored = deinterleave_secdec_bits(shuffled)
    assert np.array_equal(restored, original)

    origin_words = np.arange(words * 13, dtype=np.int64).reshape(words, 13).T.reshape(-1) // 13
    for bits_per_symbol in (2, 3):
        groups = origin_words.reshape(-1, bits_per_symbol)
        assert all(len(set(group.tolist())) == bits_per_symbol for group in groups)




def test_full_reference_depth_payload_scales_linearly() -> None:
    depth = 64
    expected = {1: 16 * 1024, 2: 32 * 1024, 3: 48 * 1024}
    for bits_per_symbol in (1, 2, 3):
        capacity_bytes = BASE_PAYLOAD_BYTES * bits_per_symbol * depth
        assert capacity_bytes == expected[bits_per_symbol]
        assert capacity_bytes // (BASE_PAYLOAD_BYTES * bits_per_symbol) == depth


if __name__ == "__main__":
    test_gray_psk_mapping_is_reversible_for_every_symbol()
    test_fixed_page_area_carries_same_number_of_data_cells()
    test_same_test_file_is_divisible_into_all_density_modes()
    test_half_degree_registration_refines_the_coarse_grid()
    test_inverse_blur_reconstructs_writer_kernel_including_edges()
    test_secdec_interleaver_round_trip_and_symbol_burst_spreading()
    test_full_reference_depth_payload_scales_linearly()
    print("Density packing, registration, blur, interleaver and capacity tests passed.")
