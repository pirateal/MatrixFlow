#!/usr/bin/env python3
"""Digital volume-holographic page-channel emulator for MatrixFlow.

This is a coherent complex-baseband multiplexing model, not a Maxwell solver,
physical diffraction simulation, material model, or physical holographic drive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from matrixflow_holo_controller import self_test as fp4_self_test
from matrixflow_holo_controller import encode_holo_address

DEPTH = 64
PAGE_HEIGHT = 64
PAGE_WIDTH = 64
PAGE_BITS = PAGE_HEIGHT * PAGE_WIDTH
PAYLOAD_BYTES = 256
PILOT_BITS = 128
HAMMING_POSITIONS = (3, 5, 6, 7, 9, 10, 11, 12)
HAMMING_PARITY = (1, 2, 4, 8)
SCHEMA = "matrixflow-virtual-volume-hologram-v1"

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def deterministic_payload(page_id: int, count: int = PAYLOAD_BYTES) -> bytes:
    seed = (0x4D46564F + page_id * 0x9E3779B1) & 0xFFFFFFFF
    return np.random.default_rng(seed).integers(0, 256, size=count, dtype=np.uint8).tobytes()

def encode_secded_13_8(data: bytes) -> np.ndarray:
    """Extended Hamming(13,8): correct one bit, detect two bits per byte."""
    out: list[int] = []
    for byte in data:
        word = [0] * 14
        for bit_index, position in enumerate(HAMMING_POSITIONS):
            word[position] = (byte >> (7 - bit_index)) & 1
        for parity in HAMMING_PARITY:
            value = 0
            for position in range(1, 13):
                if position & parity:
                    value ^= word[position]
            word[parity] = value
        word[13] = 0
        for position in range(1, 13):
            word[13] ^= word[position]
        out.extend(word[1:14])
    return np.asarray(out, dtype=np.uint8)

def decode_secded_13_8(bits: np.ndarray) -> tuple[bytes, dict]:
    values = np.asarray(bits, dtype=np.uint8).reshape(-1, 13)
    decoded = bytearray()
    corrected = 0
    detected_double = 0
    invalid = 0
    for source in values:
        word = [0] + [int(x) for x in source]
        syndrome = 0
        for parity in HAMMING_PARITY:
            check = 0
            for position in range(1, 13):
                if position & parity:
                    check ^= word[position]
            if check:
                syndrome |= parity
        overall = 0
        for position in range(1, 14):
            overall ^= word[position]
        if syndrome and overall:
            if syndrome <= 12:
                word[syndrome] ^= 1
                corrected += 1
            else:
                invalid += 1
        elif not syndrome and overall:
            word[13] ^= 1
            corrected += 1
        elif syndrome and not overall:
            detected_double += 1
        byte = 0
        for position in HAMMING_POSITIONS:
            byte = (byte << 1) | word[position]
        decoded.append(byte)
    return bytes(decoded), {
        "corrected_codewords": corrected,
        "detected_double_error_codewords": detected_double,
        "invalid_codewords": invalid,
        "uncorrectable_codewords": detected_double + invalid,
        "codewords": len(values),
    }

def pilot_pattern(page_id: int) -> np.ndarray:
    # Distinct pilot codes stop other multiplexed pages from biasing lock acquisition.
    seed = (0x4D46504C ^ (page_id * 0x9E3779B1)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=PILOT_BITS, dtype=np.uint8)

def make_page_bits(payload: bytes, page_id: int) -> tuple[np.ndarray, np.ndarray]:
    coded = encode_secded_13_8(payload)
    if PILOT_BITS + coded.size > PAGE_BITS:
        raise ValueError("page is too small for pilot and ECC-coded payload")
    frame = np.zeros(PAGE_BITS, dtype=np.uint8)
    frame[:PILOT_BITS] = pilot_pattern(page_id)
    frame[PILOT_BITS:PILOT_BITS + coded.size] = coded
    return frame, coded

class VirtualHolographicVolume:
    """Fixed-depth virtual volume with frequency-coded reference-beam channels."""

    def __init__(self, depth: int = DEPTH, quant_bits: int = 12, clip_level: float = 96.0):
        if depth < 2 or depth & (depth - 1):
            raise ValueError("depth must be a power of two")
        self.depth = depth
        self.quant_bits = quant_bits
        self.clip_level = float(clip_level)
        self.field = np.zeros((depth, PAGE_HEIGHT, PAGE_WIDTH), dtype=np.complex64)
        self.pages: dict[int, dict] = {}
        self.clip_fraction = 0.0
        self.quant_step = 0.0
        self.noise_sigma = 0.0

    def write_page(self, page_id: int, payload: bytes) -> None:
        if page_id in self.pages:
            raise ValueError(f"page {page_id} already written")
        if len(payload) != PAYLOAD_BYTES:
            raise ValueError(f"payload must be exactly {PAYLOAD_BYTES} bytes")
        bits, coded = make_page_bits(payload, page_id)
        symbols = (1.0 - 2.0 * bits.astype(np.float32)).reshape(PAGE_HEIGHT, PAGE_WIDTH)
        code = page_id % self.depth
        z = np.arange(self.depth, dtype=np.float32)
        reference = np.exp(2j * np.pi * code * z / self.depth).astype(np.complex64)
        # A shared reference code uses the same reference phase; code collisions must alias.
        phase = np.complex64(1.0 + 0.0j)
        self.field += (reference[:, None, None] * symbols[None, :, :] * phase).astype(np.complex64)
        self.pages[page_id] = {
            "payload": payload,
            "payload_sha256": sha256(payload),
            "coded_bits": coded,
            "code": code,
            "address_4d": list(encode_holo_address(page_id)),
        }

    def expose_and_quantize(self, noise_sigma: float = 0.0, seed: int = 100) -> None:
        """Apply finite dynamic range, component quantization, and detector noise."""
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

    def demodulate(self, page_id: int, detune_bins: float = 0.0) -> tuple[np.ndarray, float]:
        meta = self.pages[page_id]
        z = np.arange(self.depth, dtype=np.float32)
        reference = np.exp(-2j * np.pi * (meta["code"] + detune_bins) * z / self.depth).astype(np.complex64)
        estimate = np.einsum("z,zhw->hw", reference, self.field, optimize=True) / np.float32(self.depth)
        flat = estimate.reshape(-1)
        pilot_symbols = 1.0 - 2.0 * pilot_pattern(page_id).astype(np.float32)
        pilot_correlation = np.mean(flat[:PILOT_BITS] * pilot_symbols)
        amplitude = float(np.abs(pilot_correlation))
        phase = np.angle(pilot_correlation) if amplitude > 1e-12 else 0.0
        aligned = estimate * np.exp(-1j * phase)
        if amplitude > 1e-12:
            aligned = aligned / amplitude
        return aligned.reshape(-1), amplitude

    def read_page(self, page_id: int, detune_bins: float = 0.0) -> dict:
        meta = self.pages[page_id]
        decoded_symbols, pilot_amplitude = self.demodulate(page_id, detune_bins)
        detected_bits = (decoded_symbols.real < 0.0).astype(np.uint8)
        coded_start = PILOT_BITS
        coded_end = coded_start + meta["coded_bits"].size
        recovered_coded = detected_bits[coded_start:coded_end]
        raw_errors = int(np.count_nonzero(recovered_coded != meta["coded_bits"]))
        raw_ber = raw_errors / max(1, meta["coded_bits"].size)
        payload, ecc = decode_secded_13_8(recovered_coded)
        checksum_ok = sha256(payload) == meta["payload_sha256"]
        return {
            "page_id": page_id,
            "frequency_code": meta["code"],
            "address_4d": meta["address_4d"],
            "raw_bit_errors": raw_errors,
            "raw_ber": raw_ber,
            "pilot_amplitude": pilot_amplitude,
            "ecc": ecc,
            "checksum_ok": checksum_ok,
            "recovered_sha256": sha256(payload),
            "recovered_payload": payload,
        }

    def calibrate_read(self, page_id: int, physical_detune: float,
                       candidates: np.ndarray | None = None) -> dict:
        if candidates is None:
            candidates = np.linspace(-0.30, 0.30, 25)
        choices = []
        for correction in candidates:
            estimate, pilot_amplitude = self.demodulate(
                page_id, physical_detune + float(correction)
            )
            choices.append((pilot_amplitude, float(correction), estimate))
        score, correction, estimate = max(choices, key=lambda item: item[0])
        meta = self.pages[page_id]
        detected = (estimate.real < 0.0).astype(np.uint8)
        start = PILOT_BITS
        end = start + meta["coded_bits"].size
        raw = detected[start:end]
        payload, ecc = decode_secded_13_8(raw)
        return {
            "page_id": page_id,
            "physical_detune_bins": float(physical_detune),
            "compensation_bins": correction,
            "residual_detune_bins": float(physical_detune + correction),
            "pilot_score": score,
            "raw_bit_errors": int(np.count_nonzero(raw != meta["coded_bits"])),
            "ecc": ecc,
            "checksum_ok": sha256(payload) == meta["payload_sha256"],
            "recovered_sha256": sha256(payload),
        }

def run_capacity_sweep(depth: int, noise_sigma: float) -> list[dict]:
    results = []
    for page_count in (1, 4, 8, 16, 32, 64, 65):
        volume = VirtualHolographicVolume(depth=depth)
        originals = []
        started = time.perf_counter()
        for page_id in range(page_count):
            payload = deterministic_payload(page_id)
            originals.append(payload)
            volume.write_page(page_id, payload)
        volume.expose_and_quantize(noise_sigma=noise_sigma, seed=0xC0FFEE)
        write_ms = (time.perf_counter() - started) * 1000.0
        recovered = []
        raw_errors = corrected = uncorrectable = 0
        started = time.perf_counter()
        for page_id in range(page_count):
            read = volume.read_page(page_id)
            recovered.append(read["recovered_payload"])
            raw_errors += read["raw_bit_errors"]
            corrected += read["ecc"]["corrected_codewords"]
            uncorrectable += read["ecc"]["uncorrectable_codewords"]
        read_ms = (time.perf_counter() - started) * 1000.0
        exact_pages = sum(recovered[i] == originals[i] for i in range(page_count))
        collisions = page_count - len({meta["code"] for meta in volume.pages.values()})
        source_bytes = b"".join(originals)
        restored_bytes = b"".join(recovered)
        results.append({
            "page_count": page_count,
            "reference_code_capacity": depth,
            "code_collisions": collisions,
            "exact_pages": exact_pages,
            "failed_pages": page_count - exact_pages,
            "source_payload_bytes": len(source_bytes),
            "virtual_volume_bytes": int(volume.field.nbytes),
            "source_to_virtual_volume_ratio": len(source_bytes) / max(1, volume.field.nbytes),
            "raw_coded_bit_errors": raw_errors,
            "corrected_codewords": corrected,
            "uncorrectable_codewords": uncorrectable,
            "mean_raw_ber": raw_errors / (page_count * 13 * PAYLOAD_BYTES),
            "quantization_step": volume.quant_step,
            "clipped_component_fraction": volume.clip_fraction,
            "noise_sigma_per_volume_component": noise_sigma,
            "source_sha256": sha256(source_bytes),
            "recovered_sha256": sha256(restored_bytes),
            "object_sha256_match": source_bytes == restored_bytes,
            "write_ms": write_ms,
            "read_ms": read_ms,
        })
    return results

def run_reference_calibration(depth: int, noise_sigma: float) -> dict:
    volume = VirtualHolographicVolume(depth=depth)
    page_count = min(16, depth)
    for page_id in range(page_count):
        volume.write_page(page_id, deterministic_payload(page_id))
    volume.expose_and_quantize(noise_sigma=noise_sigma, seed=0x51A7)
    selected = (2, 7, 13) if page_count > 13 else tuple(range(page_count))
    rows = []
    for page_id in selected:
        primary = volume.read_page(page_id, detune_bins=0.20)
        calibrated = volume.calibrate_read(page_id, physical_detune=0.20)
        rows.append({
            "page_id": page_id,
            "uncalibrated_checksum_ok": primary["checksum_ok"],
            "uncalibrated_raw_bit_errors": primary["raw_bit_errors"],
            "calibrated_checksum_ok": calibrated["checksum_ok"],
            "calibrated_raw_bit_errors": calibrated["raw_bit_errors"],
            "estimated_compensation_bins": calibrated["compensation_bins"],
            "residual_detune_bins": calibrated["residual_detune_bins"],
            "pilot_score": calibrated["pilot_score"],
            "corrected_codewords": calibrated["ecc"]["corrected_codewords"],
            "uncorrectable_codewords": calibrated["ecc"]["uncorrectable_codewords"],
        })
    return {
        "physical_reference_detune_bins": 0.20,
        "tested_pages": len(rows),
        "calibrated_exact_pages": sum(row["calibrated_checksum_ok"] for row in rows),
        "uncalibrated_exact_pages": sum(row["uncalibrated_checksum_ok"] for row in rows),
        "rows": rows,
    }

def run_ecc_fault_injection() -> dict:
    original = deterministic_payload(991)
    coded = encode_secded_13_8(original)
    single = coded.copy()
    for word in range(PAYLOAD_BYTES):
        single[word * 13 + (word % 13)] ^= 1
    recovered, single_stats = decode_secded_13_8(single)
    double = coded.copy()
    double[0] ^= 1
    double[1] ^= 1
    _, double_stats = decode_secded_13_8(double)
    passed = (
        recovered == original
        and single_stats["corrected_codewords"] == PAYLOAD_BYTES
        and single_stats["uncorrectable_codewords"] == 0
        and double_stats["detected_double_error_codewords"] == 1
    )
    return {
        "single_error_per_codeword_injected": PAYLOAD_BYTES,
        "single_error_recovery_exact": recovered == original,
        "single_error_corrected_codewords": single_stats["corrected_codewords"],
        "single_error_uncorrectable_codewords": single_stats["uncorrectable_codewords"],
        "double_error_in_one_codeword_detected": double_stats["detected_double_error_codewords"] >= 1,
        "double_error_uncorrectable_codewords": double_stats["uncorrectable_codewords"],
        "result": "PASS" if passed else "FAIL",
    }

def run_experiment(label: str, output_dir: Path, depth: int = DEPTH) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    sweep = run_capacity_sweep(depth, noise_sigma=0.25)
    calibration = run_reference_calibration(depth, noise_sigma=0.25)
    ecc = run_ecc_fault_injection()
    fp4 = fp4_self_test()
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
            "volume_depth_bins": depth,
            "page_dimensions": [PAGE_HEIGHT, PAGE_WIDTH],
            "page_symbol_bits": PAGE_BITS,
            "payload_bytes_per_page": PAYLOAD_BYTES,
            "pilot_bits_per_page": PILOT_BITS,
            "ecc": "extended Hamming SECDED (13,8)",
            "quantization_bits_per_complex_component": 12,
            "quantizer_clip_level": 96.0,
            "capacity_sweep_noise_sigma": 0.25,
            "calibration_noise_sigma": 0.25,
            "reference_code": "complex spatial-frequency carrier over fixed volume-depth bins",
        },
        "capacity_sweep": sweep,
        "reference_calibration": calibration,
        "ecc_fault_injection": ecc,
        "matrixflow_fp4_controller": fp4,
        "elapsed_seconds": time.perf_counter() - started,
    }
    report_path = output_dir / f"holo-report-{label}.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("holo-results"))
    parser.add_argument("--label", default="local")
    parser.add_argument("--depth", type=int, default=DEPTH)
    args = parser.parse_args()
    run_experiment(args.label, args.output_dir, args.depth)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
