#!/usr/bin/env python3
"""Fixed-area, multi-bit-per-cell density sweep for the MatrixFlow spatial channel.

The 160x160 detector page and 2x2 logical symbol cells stay fixed. The
experiment compares 1, 2 and 3 payload-coded bits per complex symbol using
BPSK, Gray-coded QPSK and Gray-coded 8-PSK. Every mode writes the same source
file, then reconstructs it from page reads and verifies the complete file hash.

This is a synthetic coherent-baseband channel, not a physical optical medium.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

from spatial_holographic_channel import (
    PAGE_SIZE,
    SYMBOL_CELL,
    PILOT_BITS,
    REFERENCE_DEPTH,
    SpatialVirtualHolographicVolume,
    distort_page,
    impairment_for_page,
    marker_layout,
    warp_image,
)
from virtual_holographic_channel import decode_secded_13_8, encode_secded_13_8, sha256

SCHEMA = "matrixflow-holographic-density-sweep-v1"
BASE_PAYLOAD_BYTES = 256
FILE_BYTES = 7680
NOISE_SEED = 0xD31517
DATA_CODED_BITS_PER_BASE_PAGE = BASE_PAYLOAD_BYTES * 13
SYMBOL_CELL_COUNT = ((PAGE_SIZE - 40) // SYMBOL_CELL) ** 2
AVAILABLE_DATA_CELLS = SYMBOL_CELL_COUNT - PILOT_BITS
VOLUME_BYTES = REFERENCE_DEPTH * PAGE_SIZE * PAGE_SIZE * np.dtype(np.complex64).itemsize


def _make_blur_operator(size: int) -> np.ndarray:
    """Matrix for the exact 0.1/0.8/0.1 reflect-boundary blur in the writer."""
    operator = np.zeros((size, size), dtype=np.float64)
    for index in range(size):
        operator[index, index] = 0.80
        if index == 0:
            # Both reflected left and normal right taps land on column 1.
            operator[index, index + 1] = 0.20
        elif index == size - 1:
            # Both normal left and reflected right taps land on column n-2.
            operator[index, index - 1] = 0.20
        else:
            operator[index, index - 1] = 0.10
            operator[index, index + 1] = 0.10
    return operator

_BLUR_OPERATOR = _make_blur_operator(PAGE_SIZE)
_BLUR_INVERSE = np.linalg.inv(_BLUR_OPERATOR)


def unblur_page(image: np.ndarray, passes: int) -> np.ndarray:
    """Undo the known separable writer blur using its inverse linear operator.

    This is calibrated compensation for the exact synthetic kernel used in
    this channel. It is not a general physical-optics deconvolution method.
    """
    if passes < 0 or passes > 4:
        raise ValueError("blur passes must be in [0,4]")
    out = np.asarray(image, dtype=np.complex128)
    for _ in range(passes):
        out = _BLUR_INVERSE @ out @ _BLUR_INVERSE.T
    return out.astype(np.complex64)




def deterministic_file_bytes(size: int = FILE_BYTES) -> bytes:
    """Build a reproducible binary test file without relying on content heuristics."""
    output = bytearray()
    counter = 0
    while len(output) < size:
        block = hashlib.sha256(
            b"MatrixFlow density reconstruction file v1" + counter.to_bytes(8, "little")
        ).digest()
        output.extend(block)
        counter += 1
    return bytes(output[:size])


def bits_to_values(bits: np.ndarray, bits_per_symbol: int) -> np.ndarray:
    """Pack bit groups into Gray-coded M-PSK complex symbols."""
    if bits_per_symbol not in (1, 2, 3):
        raise ValueError("bits_per_symbol must be 1, 2 or 3")
    flat = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if flat.size % bits_per_symbol:
        raise ValueError("coded-bit count must be divisible by bits_per_symbol")
    groups = flat.reshape(-1, bits_per_symbol)
    values = np.zeros(groups.shape[0], dtype=np.uint8)
    for bit_index in range(bits_per_symbol):
        values = (values << 1) | groups[:, bit_index]
    gray = values ^ (values >> 1)
    phases = (2.0 * np.pi * gray.astype(np.float64)) / (1 << bits_per_symbol)
    return np.exp(1j * phases).astype(np.complex64)


def interleave_secdec_bits(coded_bits: np.ndarray) -> np.ndarray:
    """Spread neighbouring modulation bits across distinct SECDED words."""
    flat = np.asarray(coded_bits, dtype=np.uint8).reshape(-1)
    if flat.size % 13:
        raise ValueError("SECDED coded stream must contain complete 13-bit words")
    return flat.reshape(-1, 13).T.reshape(-1)


def deinterleave_secdec_bits(interleaved_bits: np.ndarray) -> np.ndarray:
    """Restore the original 13-bit SECDED word order after modulation detection."""
    flat = np.asarray(interleaved_bits, dtype=np.uint8).reshape(-1)
    if flat.size % 13:
        raise ValueError("interleaved stream must contain complete 13-bit words")
    return flat.reshape(13, -1).T.reshape(-1)


def values_to_bits(samples: np.ndarray, bits_per_symbol: int) -> np.ndarray:
    """Nearest-phase M-PSK detector followed by Gray-to-binary conversion."""
    if bits_per_symbol not in (1, 2, 3):
        raise ValueError("bits_per_symbol must be 1, 2 or 3")
    levels = 1 << bits_per_symbol
    phase = np.mod(np.angle(np.asarray(samples)), 2.0 * np.pi)
    gray = (np.rint(phase * levels / (2.0 * np.pi)).astype(np.int64) % levels)
    binary = gray.copy()
    shift = gray >> 1
    while np.any(shift):
        binary ^= shift
        shift >>= 1
    result = np.empty((binary.size, bits_per_symbol), dtype=np.uint8)
    for bit_index in range(bits_per_symbol):
        result[:, bit_index] = (
            binary >> (bits_per_symbol - bit_index - 1)
        ) & 1
    return result.reshape(-1)


def density_page_layout(page_id: int, payload: bytes, bits_per_symbol: int):
    """Create a fixed geometry page; only the PSK bits-per-cell changes."""
    expected_payload_bytes = BASE_PAYLOAD_BYTES * bits_per_symbol
    if len(payload) != expected_payload_bytes:
        raise ValueError(
            f"{bits_per_symbol}-bit mode requires {expected_payload_bytes} payload bytes"
        )
    coded = encode_secded_13_8(payload)
    interleaved = interleave_secdec_bits(coded)
    data_symbols = bits_to_values(interleaved, bits_per_symbol)
    rng = np.random.default_rng(
        (0xD31517A5 ^ (page_id * 0x9E3779B1) ^ (bits_per_symbol << 24)) & 0xFFFFFFFF
    )

    marker_mask, marker_values = marker_layout(page_id)
    top_y, top_x = np.mgrid[
        20:PAGE_SIZE - 20:SYMBOL_CELL,
        20:PAGE_SIZE - 20:SYMBOL_CELL,
    ]
    cells = np.stack(
        (
            top_y * PAGE_SIZE + top_x,
            top_y * PAGE_SIZE + top_x + 1,
            (top_y + 1) * PAGE_SIZE + top_x,
            (top_y + 1) * PAGE_SIZE + top_x + 1,
        ),
        axis=-1,
    ).reshape(-1, 4)
    cells = cells[rng.permutation(cells.shape[0])]
    pilot_indices = cells[:PILOT_BITS]
    data_indices = cells[PILOT_BITS:PILOT_BITS + data_symbols.size]
    if data_indices.shape[0] != data_symbols.size:
        raise ValueError("page geometry does not have enough symbol cells")

    pilot_bits = rng.integers(0, 2, size=PILOT_BITS, dtype=np.uint8)
    page = marker_values.astype(np.complex64)
    flat = page.reshape(-1)
    pilot_values = (1.0 - 2.0 * pilot_bits.astype(np.float32)).astype(np.complex64)
    flat[pilot_indices.reshape(-1)] = np.repeat(pilot_values, SYMBOL_CELL * SYMBOL_CELL)
    flat[data_indices.reshape(-1)] = np.repeat(data_symbols, SYMBOL_CELL * SYMBOL_CELL)

    return page, {
        "payload": payload,
        "payload_sha256": sha256(payload),
        "coded_bits": coded,
        "pilot_bits": pilot_bits,
        "pilot_indices": pilot_indices,
        "data_indices": data_indices,
        "marker_mask": marker_mask,
        "marker_values": marker_values,
        "bits_per_symbol": bits_per_symbol,
        "data_symbol_count": int(data_symbols.size),
    }


class DensityVirtualVolume(SpatialVirtualHolographicVolume):
    """Spatial virtual volume whose fixed-size cells carry 1/2/3 PSK bits."""

    def write_density_page(self, page_id: int, payload: bytes,
                           bits_per_symbol: int, severity: str) -> None:
        if page_id in self.pages:
            raise ValueError(f"page {page_id} already written")
        page, meta = density_page_layout(page_id, payload, bits_per_symbol)
        cfg = impairment_for_page(page_id, severity)
        spatial_field = distort_page(page, cfg)
        code = page_id % self.depth
        z = np.arange(self.depth, dtype=np.float32)
        reference = np.exp(2j * np.pi * code * z / self.depth).astype(np.complex64)
        self.field += (reference[:, None, None] * spatial_field[None, :, :]).astype(np.complex64)
        meta.update(
            {
                "code": code,
                "severity": severity,
                "write_impairment": cfg,
                "address_4d": [
                    (page_id >> 12) & 0xF,
                    (page_id >> 8) & 0xF,
                    (page_id >> 4) & 0xF,
                    page_id & 0xF,
                ],
            }
        )
        self.pages[page_id] = meta

    def register_page(self, page_id: int, observed: np.ndarray) -> tuple[np.ndarray, dict]:
        """Coarse geometry search followed by half-step local refinement.

        The mild test pages include 0.5-degree rotations. The legacy read head
        searched only integer degrees, so this local pass tests +/-0.5 degree
        and half-pixel offsets around the best coarse candidate.
        """
        meta = self.pages[page_id]
        marker_mask = meta["marker_mask"]
        marker_values = meta["marker_values"]
        references = marker_values[marker_mask]
        best = (-1.0, 0.0, 0.0, 0.0, observed)

        def consider(angle: float, dx: float, dy: float) -> None:
            nonlocal best
            candidate = warp_image(observed, angle, dx, dy)
            samples = candidate[marker_mask]
            correlation = np.sum(samples * references)
            score = float(np.abs(correlation) / (np.sum(np.abs(samples)) + 1e-9))
            if score > best[0]:
                best = (score, angle, dx, dy, candidate)

        for angle in (-2.0, -1.0, 0.0, 1.0, 2.0):
            for dx in (-2.0, -1.0, 0.0, 1.0, 2.0):
                for dy in (-2.0, -1.0, 0.0, 1.0, 2.0):
                    consider(angle, dx, dy)

        _, coarse_angle, coarse_dx, coarse_dy, _ = best
        for angle_offset in (-0.5, 0.0, 0.5):
            for dx_offset in (-0.5, 0.0, 0.5):
                for dy_offset in (-0.5, 0.0, 0.5):
                    consider(
                        coarse_angle + angle_offset,
                        coarse_dx + dx_offset,
                        coarse_dy + dy_offset,
                    )

        score, angle, dx, dy, aligned = best
        return aligned, {
            "fiducial_score": score,
            "correction_angle_deg": angle,
            "correction_dx": dx,
            "correction_dy": dy,
            "registration_refinement": "0.5-degree / half-pixel local search",
        }

    def read_density_page(self, page_id: int) -> dict:
        meta = self.pages[page_id]
        observed = self.demodulate(page_id)
        blur_passes = int(meta["write_impairment"]["blur_passes"])
        if blur_passes:
            observed = unblur_page(observed, blur_passes)
        aligned, registration = self.register_page(page_id, observed)
        equalized, equalizer = self.equalize_page(page_id, aligned)
        samples = equalized.reshape(-1)[meta["data_indices"]].mean(axis=1)
        detected_interleaved = values_to_bits(samples, meta["bits_per_symbol"])
        detected = deinterleave_secdec_bits(detected_interleaved)
        raw_errors = int(np.count_nonzero(detected != meta["coded_bits"]))
        payload, ecc = decode_secded_13_8(detected)
        checksum_ok = sha256(payload) == meta["payload_sha256"]
        return {
            "page_id": page_id,
            "raw_bit_errors": raw_errors,
            "raw_ber": raw_errors / max(1, meta["coded_bits"].size),
            "ecc": ecc,
            "checksum_ok": checksum_ok,
            "recovered_payload": payload,
            "recovered_sha256": sha256(payload),
            **registration,
            "equalizer": equalizer,
        }


def measure_density_mode(source_file: bytes, bits_per_symbol: int,
                         severity: str, noise_sigma: float,
                         depth: int, output_dir: Path, label: str) -> dict:
    payload_bytes_per_page = BASE_PAYLOAD_BYTES * bits_per_symbol
    if len(source_file) % payload_bytes_per_page:
        raise ValueError("test file size must be divisible by each mode's page payload")
    page_count = len(source_file) // payload_bytes_per_page
    if page_count > depth:
        raise ValueError("page count exceeds reference-code depth")

    volume = DensityVirtualVolume(depth=depth)
    started = time.perf_counter()
    for page_id in range(page_count):
        start = page_id * payload_bytes_per_page
        payload = source_file[start:start + payload_bytes_per_page]
        volume.write_density_page(page_id, payload, bits_per_symbol, severity)
    volume.expose_and_quantize(noise_sigma=noise_sigma, seed=NOISE_SEED)
    write_ms = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    reads = [volume.read_density_page(page_id) for page_id in range(page_count)]
    read_ms = (time.perf_counter() - started) * 1000.0
    recovered_file = b"".join(item["recovered_payload"] for item in reads)
    mode_name = {1: "BPSK-1bit", 2: "QPSK-2bit", 3: "8PSK-3bit"}[bits_per_symbol]
    reconstructed_path = output_dir / f"density-reconstructed-{mode_name}-{label}.bin"
    reconstructed_path.write_bytes(recovered_file)
    exact = recovered_file == source_file
    coded_bits_per_page = payload_bytes_per_page * 13
    data_symbols_per_page = coded_bits_per_page // bits_per_symbol
    return {
        "mode": mode_name,
        "bits_per_symbol": bits_per_symbol,
        "constellation_points": 1 << bits_per_symbol,
        "payload_bytes_per_page": payload_bytes_per_page,
        "page_count": page_count,
        "source_file_bytes": len(source_file),
        "reconstructed_file_bytes": len(recovered_file),
        "source_sha256": sha256(source_file),
        "reconstructed_sha256": sha256(recovered_file),
        "file_exact": exact,
        "exact_pages": sum(bool(item["checksum_ok"]) for item in reads),
        "failed_pages": sum(not bool(item["checksum_ok"]) for item in reads),
        "raw_bit_errors": sum(int(item["raw_bit_errors"]) for item in reads),
        "corrected_codewords": sum(int(item["ecc"]["corrected_codewords"]) for item in reads),
        "uncorrectable_codewords": sum(int(item["ecc"]["uncorrectable_codewords"]) for item in reads),
        "code_collisions": page_count - len({meta["code"] for meta in volume.pages.values()}),
        "detector_pixels_per_page": PAGE_SIZE * PAGE_SIZE,
        "logical_symbol_cells_per_page": SYMBOL_CELL_COUNT,
        "pilot_cells_per_page": PILOT_BITS,
        "data_cells_per_page": data_symbols_per_page,
        "total_used_cells_per_page": PILOT_BITS + data_symbols_per_page,
        "cell_occupancy_fraction": (PILOT_BITS + data_symbols_per_page) / SYMBOL_CELL_COUNT,
        "coded_bits_per_detector_pixel": coded_bits_per_page / (PAGE_SIZE * PAGE_SIZE),
        "payload_bits_per_detector_pixel": payload_bytes_per_page * 8 / (PAGE_SIZE * PAGE_SIZE),
        "payload_bits_per_data_cell": payload_bytes_per_page * 8 / data_symbols_per_page,
        "relative_payload_density_vs_bpsk": float(bits_per_symbol),
        "volume_array_bytes": int(volume.field.nbytes),
        "clipped_component_fraction": volume.clip_fraction,
        "quantization_step": volume.quant_step,
        "write_ms": write_ms,
        "read_ms": read_ms,
        "reconstructed_file": reconstructed_path.name,
        "page_diagnostics": [
            {
                "page_id": item["page_id"],
                "checksum_ok": item["checksum_ok"],
                "raw_bit_errors": item["raw_bit_errors"],
                "fiducial_score": item["fiducial_score"],
                "correction_angle_deg": item["correction_angle_deg"],
            }
            for item in reads
        ],
    }


def run_experiment(output_dir: Path, label: str, severity: str,
                   noise_sigma: float, depth: int) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_file = deterministic_file_bytes(FILE_BYTES)
    source_path = output_dir / f"density-source-{label}.bin"
    source_path.write_bytes(source_file)
    started = time.perf_counter()
    modes = [
        measure_density_mode(source_file, bits, severity, noise_sigma,
                             depth, output_dir, label)
        for bits in (1, 2, 3)
    ]

    # Fill every available reference channel with a distinct page, keeping
    # the same fixed detector geometry and per-page symbol budget.
    full_depth_capacity = []
    for bits in (1, 2, 3):
        capacity_bytes = BASE_PAYLOAD_BYTES * bits * depth
        capacity_source = deterministic_file_bytes(capacity_bytes)
        capacity_source_path = output_dir / (
            f"density-capacity-source-{bits}bit-{label}.bin"
        )
        capacity_source_path.write_bytes(capacity_source)
        capacity_result = measure_density_mode(
            capacity_source, bits, severity, noise_sigma, depth, output_dir,
            f"{label}-full{depth}-{bits}bit",
        )
        capacity_result["source_file"] = capacity_source_path.name
        full_depth_capacity.append(capacity_result)

    # Isolate 8-PSK's detector-noise operating margin under the same mild
    # spatial transform. The full-file SHA is checked at each noise point.
    noise_robustness_sweep = []
    if severity == "mild":
        for sigma in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
            result = measure_density_mode(
                source_file, 3, severity, sigma, depth, output_dir,
                f"{label}-noise-{sigma:0.2f}",
            )
            result["noise_sigma"] = sigma
            noise_robustness_sweep.append(result)

    report = {
        "schema": SCHEMA,
        "label": label,
        "environment": {
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
        "configuration": {
            "page_dimensions": [PAGE_SIZE, PAGE_SIZE],
            "symbol_cell_pixels": [SYMBOL_CELL, SYMBOL_CELL],
            "fixed_volume_depth": depth,
            "fixed_volume_array_bytes": VOLUME_BYTES,
            "source_file_bytes": FILE_BYTES,
            "ecc": "extended Hamming SECDED (13,8)",
            "pilot_cells_per_page": PILOT_BITS,
            "spatial_profile": severity,
            "registration_search": "integer coarse grid plus 0.5-degree / half-pixel local refinement",
            "blur_compensation": "inverse of exact writer 0.1/0.8/0.1 separable kernel; passes from page metadata",
            "ecc_interleaver": "13-bit SECDED codeword matrix transposed before PSK mapping and restored before decode",
            "detector_noise_sigma": noise_sigma,
            "quantization_bits_per_complex_component": 12,
            "constellations": ["BPSK", "Gray-coded QPSK", "Gray-coded 8-PSK"],
            "full_depth_capacity": "all reference channels populated; one distinct page per depth bin",
            "noise_robustness_profile": [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30] if severity == "mild" else [],
        },
        "source_file": source_path.name,
        "source_sha256": sha256(source_file),
        "modes": modes,
        "full_depth_capacity_sweep": full_depth_capacity,
        "8psk_noise_robustness_sweep": noise_robustness_sweep,
        "elapsed_seconds": time.perf_counter() - started,
    }
    report_path = output_dir / f"holo-density-report-{label}.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("holo-density-results"))
    parser.add_argument("--label", default="local")
    parser.add_argument("--severity", choices=("clean", "mild", "challenge"), default="mild")
    parser.add_argument("--noise-sigma", type=float, default=0.25)
    parser.add_argument("--depth", type=int, default=REFERENCE_DEPTH)
    args = parser.parse_args()
    if not math.isfinite(args.noise_sigma) or args.noise_sigma < 0:
        raise SystemExit("noise sigma must be finite and non-negative")
    run_experiment(args.output_dir, args.label, args.severity, args.noise_sigma, args.depth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
