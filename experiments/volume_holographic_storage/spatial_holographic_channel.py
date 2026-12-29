#!/usr/bin/env python3
"""Spatially impaired virtual volume-holographic channel for MatrixFlow.

This extends the first complex-baseband model with page-plane blur, rotation,
translation, illumination gradients and phase ramps. It is still a digital
surrogate: no Maxwell equations, refractive-index grating or optical hardware.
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

from matrixflow_holo_controller import self_test as fp4_self_test
from virtual_holographic_channel import (
    DEPTH,
    PAYLOAD_BYTES,
    decode_secded_13_8,
    deterministic_payload,
    encode_secded_13_8,
    sha256,
)

PAGE_SIZE = 160
PAGE_BITS = PAGE_SIZE * PAGE_SIZE
FIDUCIAL_SIZE = 16
SYMBOL_CELL = 2
PILOT_BITS = 128
REFERENCE_DEPTH = DEPTH
SCHEMA = "matrixflow-spatial-volume-hologram-v1"

def marker_layout(page_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a four-corner fiducial mask and page-specific known +/-1 symbols."""
    mask = np.zeros((PAGE_SIZE, PAGE_SIZE), dtype=bool)
    values = np.zeros((PAGE_SIZE, PAGE_SIZE), dtype=np.float32)
    rng = np.random.default_rng((0x4D464D4B ^ (page_id * 0x45D9F3B)) & 0xFFFFFFFF)
    for y0, x0 in (
        (2, 2),
        (2, PAGE_SIZE - FIDUCIAL_SIZE - 2),
        (PAGE_SIZE - FIDUCIAL_SIZE - 2, 2),
        (PAGE_SIZE - FIDUCIAL_SIZE - 2, PAGE_SIZE - FIDUCIAL_SIZE - 2),
    ):
        block = rng.integers(0, 2, size=(FIDUCIAL_SIZE, FIDUCIAL_SIZE), dtype=np.uint8)
        mask[y0:y0 + FIDUCIAL_SIZE, x0:x0 + FIDUCIAL_SIZE] = True
        values[y0:y0 + FIDUCIAL_SIZE, x0:x0 + FIDUCIAL_SIZE] = 1.0 - 2.0 * block
    return mask, values

def page_layout(page_id: int, payload: bytes) -> tuple[np.ndarray, dict]:
    if len(payload) != PAYLOAD_BYTES:
        raise ValueError(f"payload must be exactly {PAYLOAD_BYTES} bytes")
    marker_mask, marker_values = marker_layout(page_id)
    # Each coded symbol occupies a 2x2 detector-cell block. The central 120x120
    # region gives 60x60=3600 cells, enough for 128 pilots + 3328 ECC bits.
    # A 20-pixel guard separates this payload window from the corner fiducials.
    rng = np.random.default_rng((0x4D46504C ^ (page_id * 0x9E3779B1)) & 0xFFFFFFFF)
    top_y, top_x = np.mgrid[20:PAGE_SIZE - 20:SYMBOL_CELL,
                            20:PAGE_SIZE - 20:SYMBOL_CELL]
    cells = np.stack((
        top_y * PAGE_SIZE + top_x,
        top_y * PAGE_SIZE + top_x + 1,
        (top_y + 1) * PAGE_SIZE + top_x,
        (top_y + 1) * PAGE_SIZE + top_x + 1,
    ), axis=-1).reshape(-1, 4)
    cells = cells[rng.permutation(cells.shape[0])]
    pilot_indices = cells[:PILOT_BITS]
    coded = encode_secded_13_8(payload)
    data_indices = cells[PILOT_BITS:PILOT_BITS + coded.size]
    if data_indices.shape[0] != coded.size:
        raise ValueError("page does not have enough 2x2 symbol cells")
    pilot = rng.integers(0, 2, size=PILOT_BITS, dtype=np.uint8)
    page = marker_values.copy()
    flat = page.reshape(-1)
    flat[pilot_indices.reshape(-1)] = np.repeat(
        1.0 - 2.0 * pilot.astype(np.float32), SYMBOL_CELL * SYMBOL_CELL
    )
    flat[data_indices.reshape(-1)] = np.repeat(
        1.0 - 2.0 * coded.astype(np.float32), SYMBOL_CELL * SYMBOL_CELL
    )
    meta = {
        "payload": payload,
        "payload_sha256": sha256(payload),
        "coded_bits": coded,
        "pilot_bits": pilot,
        "pilot_indices": pilot_indices,
        "data_indices": data_indices,
        "marker_mask": marker_mask,
        "marker_values": marker_values,
    }
    return page, meta

def warp_image(image: np.ndarray, angle_deg: float = 0.0,
               dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    """Bilinear spatial warp; positive parameters rotate/translate the page."""
    height, width = image.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    theta = math.radians(angle_deg)
    cosine = math.cos(theta)
    sine = math.sin(theta)
    x_shifted = xx - cx - dx
    y_shifted = yy - cy - dy
    source_x = cosine * x_shifted + sine * y_shifted + cx
    source_y = -sine * x_shifted + cosine * y_shifted + cy
    x0 = np.floor(source_x).astype(np.int32)
    y0 = np.floor(source_y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = source_x - x0
    wy = source_y - y0
    result = np.zeros_like(image, dtype=np.complex64 if np.iscomplexobj(image) else np.float32)

    def add_sample(xi: np.ndarray, yi: np.ndarray, weight: np.ndarray) -> None:
        valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
        if np.any(valid):
            result[valid] += image[yi[valid], xi[valid]] * weight[valid]

    add_sample(x0, y0, (1.0 - wx) * (1.0 - wy))
    add_sample(x1, y0, wx * (1.0 - wy))
    add_sample(x0, y1, (1.0 - wx) * wy)
    add_sample(x1, y1, wx * wy)
    return result

def blur_image(image: np.ndarray, passes: int) -> np.ndarray:
    if passes < 0 or passes > 4:
        raise ValueError("blur passes must be in [0,4]")
    out = image.astype(np.complex64, copy=True)
    for _ in range(passes):
        padded = np.pad(out, ((0, 0), (1, 1)), mode="reflect")
        out = (0.10 * padded[:, :-2] + 0.80 * padded[:, 1:-1] + 0.10 * padded[:, 2:]).astype(np.complex64)
        padded = np.pad(out, ((1, 1), (0, 0)), mode="reflect")
        out = (0.10 * padded[:-2, :] + 0.80 * padded[1:-1, :] + 0.10 * padded[2:, :]).astype(np.complex64)
    return out

def impairment_for_page(page_id: int, severity: str) -> dict:
    if severity == "clean":
        return {
            "angle_deg": 0.0, "dx": 0.0, "dy": 0.0, "blur_passes": 0,
            "phase_offset": 0.0, "phase_x": 0.0, "phase_y": 0.0,
            "gain_x": 0.0, "gain_y": 0.0,
        }
    if severity == "mild":
        angle_values = (-1.0, -0.5, 0.0, 0.5, 1.0)
        dx_values = (-1.0, 0.0, 1.0)
        dy_values = (1.0, -1.0, 0.0)
        return {
            "angle_deg": angle_values[page_id % len(angle_values)],
            "dx": dx_values[page_id % len(dx_values)],
            "dy": dy_values[(page_id // 2) % len(dy_values)],
            "blur_passes": 1,
            "phase_offset": 0.12 + 0.01 * (page_id % 3),
            "phase_x": 0.12,
            "phase_y": -0.10,
            "gain_x": 0.12,
            "gain_y": -0.08,
        }
    if severity == "challenge":
        angle_values = (-2.0, -1.0, 0.0, 1.0, 2.0)
        shift_values = (-2.0, -1.0, 0.0, 1.0, 2.0)
        return {
            "angle_deg": angle_values[page_id % len(angle_values)],
            "dx": shift_values[(page_id * 2) % len(shift_values)],
            "dy": shift_values[(page_id * 3 + 1) % len(shift_values)],
            "blur_passes": 2,
            "phase_offset": 0.22,
            "phase_x": 0.28,
            "phase_y": -0.24,
            "gain_x": 0.22,
            "gain_y": -0.18,
        }
    raise ValueError(f"unknown severity profile: {severity}")

def distort_page(page: np.ndarray, cfg: dict) -> np.ndarray:
    size = PAGE_SIZE
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    xn = (xx - (size - 1) / 2.0) / ((size - 1) / 2.0)
    yn = (yy - (size - 1) / 2.0) / ((size - 1) / 2.0)
    gain = 1.0 + cfg["gain_x"] * xn + cfg["gain_y"] * yn
    phase = cfg["phase_offset"] + cfg["phase_x"] * xn + cfg["phase_y"] * yn
    field = (page * gain * np.exp(1j * phase)).astype(np.complex64)
    field = warp_image(field, cfg["angle_deg"], cfg["dx"], cfg["dy"])
    field = blur_image(field, cfg["blur_passes"])
    return field

class SpatialVirtualHolographicVolume:
    """Shared coherent volume with spatially impaired page-plane wavefronts."""

    def __init__(self, depth: int = REFERENCE_DEPTH, quant_bits: int = 12,
                 clip_level: float = 96.0):
        if depth < 2 or depth & (depth - 1):
            raise ValueError("depth must be a power of two")
        self.depth = depth
        self.quant_bits = quant_bits
        self.clip_level = float(clip_level)
        self.field = np.zeros((depth, PAGE_SIZE, PAGE_SIZE), dtype=np.complex64)
        self.pages: dict[int, dict] = {}
        self.clip_fraction = 0.0
        self.quant_step = 0.0
        self.noise_sigma = 0.0

    def write_page(self, page_id: int, payload: bytes, severity: str = "clean") -> None:
        if page_id in self.pages:
            raise ValueError(f"page {page_id} already written")
        page, meta = page_layout(page_id, payload)
        cfg = impairment_for_page(page_id, severity)
        spatial_field = distort_page(page, cfg)
        code = page_id % self.depth
        z = np.arange(self.depth, dtype=np.float32)
        reference = np.exp(2j * np.pi * code * z / self.depth).astype(np.complex64)
        self.field += (reference[:, None, None] * spatial_field[None, :, :]).astype(np.complex64)
        meta.update({
            "code": code,
            "severity": severity,
            "write_impairment": cfg,
            "address_4d": [
                (page_id >> 12) & 0xF, (page_id >> 8) & 0xF,
                (page_id >> 4) & 0xF, page_id & 0xF,
            ],
        })
        self.pages[page_id] = meta

    def expose_and_quantize(self, noise_sigma: float = 0.25, seed: int = 100) -> None:
        self.noise_sigma = float(noise_sigma)
        max_code = (1 << self.quant_bits) - 1
        scale = max_code / (2.0 * self.clip_level)
        real = self.field.real
        imag = self.field.imag
        clipped = (np.abs(real) > self.clip_level) | (np.abs(imag) > self.clip_level)
        self.clip_fraction = float(np.count_nonzero(clipped) / clipped.size)
        q_real = np.rint((np.clip(real, -self.clip_level, self.clip_level) + self.clip_level) * scale)
        q_imag = np.rint((np.clip(imag, -self.clip_level, self.clip_level) + self.clip_level) * scale)
        real_q = (q_real / scale - self.clip_level).astype(np.float32)
        imag_q = (q_imag / scale - self.clip_level).astype(np.float32)
        self.quant_step = 1.0 / scale
        self.field = (real_q + 1j * imag_q).astype(np.complex64)
        if noise_sigma:
            rng = np.random.default_rng(seed)
            noise = rng.normal(0.0, noise_sigma, size=self.field.shape)
            noise = noise + 1j * rng.normal(0.0, noise_sigma, size=self.field.shape)
            self.field += noise.astype(np.complex64)

    def demodulate(self, page_id: int) -> np.ndarray:
        meta = self.pages[page_id]
        z = np.arange(self.depth, dtype=np.float32)
        ref = np.exp(-2j * np.pi * meta["code"] * z / self.depth).astype(np.complex64)
        return (np.einsum("z,zhw->hw", ref, self.field, optimize=True) /
                np.float32(self.depth)).astype(np.complex64)

    def register_page(self, page_id: int, observed: np.ndarray) -> tuple[np.ndarray, dict]:
        """Find page rotation/translation by maximizing known corner-fiducial correlation."""
        meta = self.pages[page_id]
        marker_mask = meta["marker_mask"]
        marker_values = meta["marker_values"]
        best = (-1.0, 0.0, 0.0, 0.0, observed)
        for angle in (-2.0, -1.0, 0.0, 1.0, 2.0):
            for dx in (-2.0, -1.0, 0.0, 1.0, 2.0):
                for dy in (-2.0, -1.0, 0.0, 1.0, 2.0):
                    candidate = warp_image(observed, angle, dx, dy)
                    samples = candidate[marker_mask]
                    references = marker_values[marker_mask]
                    correlation = np.sum(samples * references)
                    score = float(np.abs(correlation) / (np.sum(np.abs(samples)) + 1e-9))
                    if score > best[0]:
                        best = (score, angle, dx, dy, candidate)
        score, angle, dx, dy, aligned = best
        return aligned, {
            "fiducial_score": score,
            "correction_angle_deg": angle,
            "correction_dx": dx,
            "correction_dy": dy,
        }

    def equalize_page(self, page_id: int, aligned: np.ndarray) -> tuple[np.ndarray, dict]:
        """Estimate low-order phase and illumination gradients from distributed pilots."""
        meta = self.pages[page_id]
        size = PAGE_SIZE
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
        xn = (xx - (size - 1) / 2.0) / ((size - 1) / 2.0)
        yn = (yy - (size - 1) / 2.0) / ((size - 1) / 2.0)
        indices = meta["pilot_indices"]
        expected = 1.0 - 2.0 * meta["pilot_bits"].astype(np.float64)
        pilot_samples = aligned.reshape(-1)[indices].mean(axis=1) * expected
        pilot_phase = np.angle(pilot_samples)
        # Use one centre coordinate per 2x2 pilot cell, not four detector pixels.
        top_left = indices[:, 0]
        pilot_x = (top_left % size).astype(np.float64) + 0.5
        pilot_y = (top_left // size).astype(np.float64) + 0.5
        pilot_xn = (pilot_x - (size - 1) / 2.0) / ((size - 1) / 2.0)
        pilot_yn = (pilot_y - (size - 1) / 2.0) / ((size - 1) / 2.0)
        design = np.column_stack((np.ones(indices.shape[0]), pilot_xn, pilot_yn))
        phase_coeffs, *_ = np.linalg.lstsq(design, pilot_phase, rcond=None)
        phase_field = (phase_coeffs[0] + phase_coeffs[1] * xn +
                       phase_coeffs[2] * yn)
        corrected_phase = aligned * np.exp(-1j * phase_field).astype(np.complex64)
        amplitudes = np.abs(pilot_samples)
        gain_coeffs, *_ = np.linalg.lstsq(design, amplitudes, rcond=None)
        gain_field = np.maximum(
            0.20, gain_coeffs[0] + gain_coeffs[1] * xn + gain_coeffs[2] * yn
        )
        equalized = corrected_phase / gain_field.astype(np.float32)
        return equalized, {
            "phase_coefficients": [float(v) for v in phase_coeffs],
            "gain_coefficients": [float(v) for v in gain_coeffs],
            "pilot_amplitude_mean": float(np.mean(amplitudes)),
        }

    def read_page(self, page_id: int) -> dict:
        meta = self.pages[page_id]
        observed = self.demodulate(page_id)
        aligned, registration = self.register_page(page_id, observed)
        equalized, equalizer = self.equalize_page(page_id, aligned)
        flat = equalized.real.reshape(-1)
        coded_symbols = flat[meta["data_indices"]].mean(axis=1)
        detected = (coded_symbols < 0.0).astype(np.uint8)
        raw_errors = int(np.count_nonzero(detected != meta["coded_bits"]))
        payload, ecc = decode_secded_13_8(detected)
        checksum_ok = sha256(payload) == meta["payload_sha256"]
        return {
            "page_id": page_id,
            "reference_code": meta["code"],
            "address_4d": meta["address_4d"],
            "raw_bit_errors": raw_errors,
            "raw_ber": raw_errors / max(1, meta["coded_bits"].size),
            "ecc": ecc,
            "checksum_ok": checksum_ok,
            "recovered_payload": payload,
            "recovered_sha256": sha256(payload),
            **registration,
            "equalizer": equalizer,
        }

def build_volume(page_count: int, depth: int, severity: str,
                 noise_sigma: float, seed: int) -> tuple[SpatialVirtualHolographicVolume, list[bytes], float]:
    volume = SpatialVirtualHolographicVolume(depth=depth)
    originals = []
    started = time.perf_counter()
    for page_id in range(page_count):
        payload = deterministic_payload(page_id)
        originals.append(payload)
        volume.write_page(page_id, payload, severity)
    volume.expose_and_quantize(noise_sigma=noise_sigma, seed=seed)
    return volume, originals, (time.perf_counter() - started) * 1000.0

def measure_volume(page_count: int, depth: int, severity: str,
                   noise_sigma: float, seed: int) -> dict:
    volume, originals, write_ms = build_volume(page_count, depth, severity, noise_sigma, seed)
    started = time.perf_counter()
    reads = [volume.read_page(page_id) for page_id in range(page_count)]
    read_ms = (time.perf_counter() - started) * 1000.0
    restored = [r["recovered_payload"] for r in reads]
    source_bytes = b"".join(originals)
    restored_bytes = b"".join(restored)
    return {
        "page_count": page_count,
        "severity": severity,
        "noise_sigma": noise_sigma,
        "exact_pages": sum(r["checksum_ok"] for r in reads),
        "failed_pages": sum(not r["checksum_ok"] for r in reads),
        "code_collisions": page_count - len({m["code"] for m in volume.pages.values()}),
        "raw_bit_errors": sum(r["raw_bit_errors"] for r in reads),
        "corrected_codewords": sum(r["ecc"]["corrected_codewords"] for r in reads),
        "uncorrectable_codewords": sum(r["ecc"]["uncorrectable_codewords"] for r in reads),
        "mean_fiducial_score": float(np.mean([r["fiducial_score"] for r in reads])),
        "mean_abs_rotation_error_deg": float(np.mean([
            abs(r["correction_angle_deg"] + volume.pages[r["page_id"]]["write_impairment"]["angle_deg"])
            for r in reads
        ])),
        "source_payload_bytes": len(source_bytes),
        "source_sha256": sha256(source_bytes),
        "recovered_sha256": sha256(restored_bytes),
        "object_sha256_match": source_bytes == restored_bytes,
        "volume_array_bytes": int(volume.field.nbytes),
        "clipped_component_fraction": volume.clip_fraction,
        "quantization_step": volume.quant_step,
        "write_ms": write_ms,
        "read_ms": read_ms,
        "page_diagnostics": [
            {
                "page_id": r["page_id"],
                "checksum_ok": r["checksum_ok"],
                "raw_bit_errors": r["raw_bit_errors"],
                "fiducial_score": r["fiducial_score"],
                "correction_angle_deg": r["correction_angle_deg"],
                "correction_dx": r["correction_dx"],
                "correction_dy": r["correction_dy"],
                "phase_coefficients": r["equalizer"]["phase_coefficients"],
                "gain_coefficients": r["equalizer"]["gain_coefficients"],
            }
            for r in reads
        ],
    }

def run_experiment(label: str, output_dir: Path, depth: int = DEPTH) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    sweep = [
        measure_volume(count, depth, "mild", noise_sigma=0.25, seed=0xA11CE)
        for count in (1, 8, 16, 32, 64, 65)
    ]
    challenge = measure_volume(16, depth, "challenge", noise_sigma=0.45, seed=0xBADC0DE)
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
            "reference_depth_bins": depth,
            "page_dimensions": [PAGE_SIZE, PAGE_SIZE],
            "payload_bytes_per_page": PAYLOAD_BYTES,
            "ecc": "extended Hamming SECDED (13,8)",
            "fiducials": "four page-specific 8x8 corner patterns",
            "pilot": "128 page-specific distributed pilot symbols",
            "geometric_registration_search": {
                "angles_deg": [-2, -1, 0, 1, 2],
                "translations_pixels": [-2, -1, 0, 1, 2],
            },
            "equalizer": "least-squares affine phase and illumination planes from pilot samples",
            "spatial_distortions": [
                "rotation", "translation", "3x3 separable blur",
                "linear illumination gradient", "linear phase ramp",
            ],
            "quantization_bits_per_complex_component": 12,
            "quantizer_clip_level": 96.0,
            "mild_noise_sigma": 0.25,
            "challenge_noise_sigma": 0.45,
        },
        "mild_capacity_sweep": sweep,
        "challenge_profile": challenge,
        "matrixflow_fp4_controller": fp4_self_test(),
        "elapsed_seconds": time.perf_counter() - started,
    }
    path = output_dir / f"holo-spatial-report-{label}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("holo-spatial-results"))
    parser.add_argument("--label", default="local")
    parser.add_argument("--depth", type=int, default=DEPTH)
    args = parser.parse_args()
    run_experiment(args.label, args.output_dir, args.depth)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
