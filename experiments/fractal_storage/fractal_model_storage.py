#!/usr/bin/env python3
"""MatrixFlow algorithmic and inverse-fractal image storage experiment."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import platform
import struct
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PREVIOUS_DISTRIBUTED_8K_SHA256 = (
    "3fc7dc44b5320fd7befbfa5d2b87902b3c361eec86efbaa67a29e9becf358dd0"
)
EIGHT_K_WIDTH = 7680
EIGHT_K_HEIGHT = 4320
EIGHT_K_ITERATIONS = 254
RAW_8K_BYTES = EIGHT_K_WIDTH * EIGHT_K_HEIGHT
IFS_MAGIC = b"MFIF"
IFS_HEADER = struct.Struct("<4sHHHHHHB")
EXACT_BUNDLE_MAGIC = b"MFEX"


def sha256_bytes(value: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(value).hexdigest()


def write_json(path: Path, value: dict) -> int:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(payload)
    return len(payload)


_KERNEL_LIBRARY = None


def load_kernel(path: Path):
    global _KERNEL_LIBRARY
    _KERNEL_LIBRARY = ctypes.CDLL(str(path))
    function = _KERNEL_LIBRARY.mf_render_mandelbrot
    function.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    function.restype = ctypes.c_int
    return function


def render_mandelbrot(function, width: int, height: int, max_iter: int) -> np.ndarray:
    output = np.empty((height, width), dtype=np.uint8, order="C")
    pointer = output.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    status = function(pointer, output.size, width, height, max_iter)
    if status != 0:
        raise RuntimeError(f"native Mandelbrot kernel returned status {status}")
    return output


def save_gray_png(path: Path, pixels: np.ndarray) -> int:
    Image.fromarray(np.asarray(pixels, dtype=np.uint8), mode="L").save(
        path, format="PNG", optimize=False, compress_level=6
    )
    return path.stat().st_size


def make_domain_pool(source: np.ndarray, block: int, step: int):
    height, width = source.shape
    coordinates: list[tuple[int, int]] = []
    variants: list[np.ndarray] = []
    labels: list[tuple[int, int]] = []

    for dy in range(0, height - 2 * block + 1, step):
        for dx in range(0, width - 2 * block + 1, step):
            domain = source[dy:dy + 2 * block, dx:dx + 2 * block].astype(np.float64)
            reduced = domain.reshape(block, 2, block, 2).mean(axis=(1, 3))
            domain_index = len(coordinates)
            coordinates.append((dy, dx))
            for mirrored in range(2):
                oriented = np.fliplr(reduced) if mirrored else reduced
                for rotation in range(4):
                    transformed = np.rot90(oriented, rotation)
                    variants.append(np.ascontiguousarray(transformed.reshape(-1)))
                    labels.append((domain_index, mirrored * 4 + rotation))

    if not variants:
        raise ValueError("domain pool is empty; image is too small for selected block size")
    return np.stack(variants), coordinates, labels


def encode_fractal_ifs(source: np.ndarray, block: int = 8, step: int = 8,
                       iterations: int = 12, initial: int = 128) -> bytes:
    """Encode range blocks as contractive affine maps from larger domain blocks."""
    height, width = source.shape
    if height % block or width % block:
        raise ValueError("image dimensions must be multiples of range block size")
    candidates, coordinates, labels = make_domain_pool(source, block, step)
    domain_mean = candidates.mean(axis=1)
    centered_domains = candidates - domain_mean[:, None]
    domain_energy = np.sum(centered_domains * centered_domains, axis=1)
    encoded_records = bytearray()
    target_float = source.astype(np.float64)
    grid_width = width // block
    grid_height = height // block

    for row in range(grid_height):
        y0 = row * block
        for column in range(grid_width):
            x0 = column * block
            target = target_float[y0:y0 + block, x0:x0 + block].reshape(-1)
            target_mean = float(target.mean())
            centered_target = target - target_mean
            numerator = np.sum(centered_domains * centered_target[None, :], axis=1)
            alpha = np.divide(
                numerator, domain_energy,
                out=np.zeros_like(numerator), where=domain_energy > 1e-12
            )
            # A strict contraction bound ensures a stable fixed-point decoder.
            alpha = np.clip(alpha, -0.95, 0.95)
            offset = np.clip(target_mean - alpha * domain_mean, 0.0, 255.0)
            alpha_q = np.clip(np.rint(alpha * 127.0), -121, 121).astype(np.int8)
            offset_q = np.clip(np.rint(offset), 0, 255).astype(np.uint8)
            predicted = (
                candidates * (alpha_q.astype(np.float64)[:, None] / 127.0)
                + offset_q.astype(np.float64)[:, None]
            )
            mse = np.mean((predicted - target[None, :]) ** 2, axis=1)
            best = int(np.argmin(mse))
            domain_index, transform = labels[best]
            encoded_records.extend(struct.pack(
                "<BBbB", domain_index, transform,
                int(alpha_q[best]), int(offset_q[best])
            ))

    record_count = grid_width * grid_height
    header = IFS_HEADER.pack(
        IFS_MAGIC, width, height, block, step, iterations, record_count, initial
    )
    return header + bytes(encoded_records)


def decode_fractal_ifs(model: bytes) -> np.ndarray:
    """Iterate the stored contractive maps from a flat initial image."""
    if len(model) < IFS_HEADER.size:
        raise ValueError("fractal model is truncated")
    magic, width, height, block, step, iterations, record_count, initial = (
        IFS_HEADER.unpack_from(model, 0)
    )
    if magic != IFS_MAGIC or block < 2 or step < 1 or iterations < 1:
        raise ValueError("invalid fractal model header")
    if width % block or height % block:
        raise ValueError("invalid fractal model dimensions")
    expected_records = (width // block) * (height // block)
    if record_count != expected_records:
        raise ValueError("fractal model record count mismatch")
    expected_length = IFS_HEADER.size + record_count * 4
    if len(model) != expected_length:
        raise ValueError("fractal model payload length mismatch")

    domain_coordinates = [
        (dy, dx)
        for dy in range(0, height - 2 * block + 1, step)
        for dx in range(0, width - 2 * block + 1, step)
    ]
    current = np.full((height, width), float(initial), dtype=np.float64)
    grid_width = width // block

    for _ in range(iterations):
        following = np.empty_like(current)
        for record_index in range(record_count):
            domain_index, transform, alpha, offset = struct.unpack_from(
                "<BBbB", model, IFS_HEADER.size + record_index * 4
            )
            if domain_index >= len(domain_coordinates) or transform >= 8:
                raise ValueError("fractal model contains an invalid domain reference")
            dy, dx = domain_coordinates[domain_index]
            domain = current[dy:dy + 2 * block, dx:dx + 2 * block]
            reduced = domain.reshape(block, 2, block, 2).mean(axis=(1, 3))
            if transform >= 4:
                reduced = np.fliplr(reduced)
            reduced = np.rot90(reduced, transform & 3)

            range_y = (record_index // grid_width) * block
            range_x = (record_index % grid_width) * block
            prediction = (float(alpha) / 127.0) * reduced + float(offset)
            following[range_y:range_y + block, range_x:range_x + block] = np.clip(
                np.rint(prediction), 0, 255
            )
        current = following

    return current.astype(np.uint8)


def psnr(original: np.ndarray, reconstructed: np.ndarray) -> tuple[float, float, float]:
    difference = original.astype(np.float64) - reconstructed.astype(np.float64)
    mse = float(np.mean(difference * difference))
    mae = float(np.mean(np.abs(difference)))
    value = float("inf") if mse == 0.0 else 20.0 * math.log10(255.0 / math.sqrt(mse))
    return mse, mae, value


def run_fractal_image_test(input_image: Path, output_dir: Path, label: str):
    image_bytes = input_image.read_bytes()
    image = Image.open(input_image)
    input_dimensions = image.size
    input_mode = image.mode
    gray = ImageOps.fit(
        image.convert("L"), (128, 128),
        method=Image.Resampling.LANCZOS, centering=(0.5, 0.5)
    )
    source = np.asarray(gray, dtype=np.uint8).copy()
    source_raw = source.tobytes()
    source_sha = sha256_bytes(source_raw)

    source_png = output_dir / f"real-source-{label}.png"
    gray.save(source_png, format="PNG", optimize=False, compress_level=6)
    source_png_bytes = source_png.stat().st_size
    raw_zlib = zlib.compress(source_raw, level=9)

    started = time.perf_counter()
    model = encode_fractal_ifs(source, block=8, step=8, iterations=12, initial=128)
    encode_seconds = time.perf_counter() - started
    model_path = output_dir / f"ifs-model-{label}.bin"
    model_path.write_bytes(model)

    started = time.perf_counter()
    lossy = decode_fractal_ifs(model)
    decode_seconds = time.perf_counter() - started
    lossy_path = output_dir / f"ifs-reconstructed-lossy-{label}.png"
    lossy_png_bytes = save_gray_png(lossy_path, lossy)

    mse, mae, quality_psnr = psnr(source, lossy)
    lossy_sha = sha256_bytes(lossy.tobytes())

    # Store an exact signed residual on top of the approximate fractal image.
    residual = source.astype(np.int16) - lossy.astype(np.int16)
    residual_raw = residual.astype("<i2", copy=False).tobytes()
    residual_compressed = zlib.compress(residual_raw, level=9)
    restored = lossy.astype(np.int16) + np.frombuffer(
        zlib.decompress(residual_compressed), dtype="<i2"
    ).reshape(source.shape)
    restored = np.clip(restored, 0, 255).astype(np.uint8)
    exact = np.array_equal(restored, source)
    if not exact:
        raise AssertionError("model-plus-residual did not restore the source exactly")

    residual_path = output_dir / f"ifs-residual-{label}.zlib"
    residual_path.write_bytes(residual_compressed)
    exact_bundle = (
        EXACT_BUNDLE_MAGIC
        + struct.pack("<II", len(model), len(residual_compressed))
        + model + residual_compressed
    )
    exact_bundle_path = output_dir / f"ifs-exact-bundle-{label}.bin"
    exact_bundle_path.write_bytes(exact_bundle)
    exact_image_path = output_dir / f"ifs-reconstructed-exact-{label}.png"
    exact_png_bytes = save_gray_png(exact_image_path, restored)

    return {
        "source_file": input_image.name,
        "source_file_bytes": len(image_bytes),
        "source_file_sha256": sha256_bytes(image_bytes),
        "source_dimensions": list(input_dimensions),
        "source_mode": input_mode,
        "working_dimensions": [128, 128],
        "working_pixel_bytes": len(source_raw),
        "working_pixel_sha256": source_sha,
        "working_source_png_bytes": source_png_bytes,
        "raw_zlib_bytes": len(raw_zlib),
        "ifs": {
            "range_block": 8,
            "domain_block": 16,
            "domain_step": 8,
            "domain_transforms": 8,
            "iterations": 12,
            "records": 256,
            "model_bytes": len(model),
            "model_sha256": sha256_bytes(model),
            "model_only_ratio_vs_raw": len(source_raw) / len(model),
            "encode_seconds": round(encode_seconds, 6),
            "decode_seconds": round(decode_seconds, 6),
            "lossy_reconstruction_sha256": lossy_sha,
            "mse": mse,
            "mae": mae,
            "psnr_db": quality_psnr,
            "lossy_png_bytes": lossy_png_bytes,
            "residual_raw_bytes": len(residual_raw),
            "residual_compressed_bytes": len(residual_compressed),
            "exact_bundle_bytes": len(exact_bundle),
            "exact_bundle_ratio_vs_raw": len(source_raw) / len(exact_bundle),
            "exact_bundle_vs_zlib_raw_ratio": len(exact_bundle) / len(raw_zlib),
            "exact_roundtrip": exact,
            "exact_reconstruction_sha256": sha256_bytes(restored.tobytes()),
            "exact_png_bytes": exact_png_bytes,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-image", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--kernel-library", required=True, type=Path)
    parser.add_argument("--kernel-source", required=True, type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    render = load_kernel(args.kernel_library)

    started = time.perf_counter()
    pixels = render_mandelbrot(
        render, EIGHT_K_WIDTH, EIGHT_K_HEIGHT, EIGHT_K_ITERATIONS
    )
    render_seconds = time.perf_counter() - started
    pixel_sha = sha256_bytes(pixels.tobytes())
    if pixel_sha != PREVIOUS_DISTRIBUTED_8K_SHA256:
        raise AssertionError(
            "Mandelbrot pixel hash differs from previous distributed 8K baseline: "
            + pixel_sha
        )

    model = {
        "format": "matrixflow-procedural-image-model",
        "version": 1,
        "algorithm_id": "matrixflow.mandelbrot.native-binary64.v1",
        "width": EIGHT_K_WIDTH,
        "height": EIGHT_K_HEIGHT,
        "max_iterations": EIGHT_K_ITERATIONS,
        "complex_plane": {
            "real_min": -2.25, "real_span": 3.0,
            "imag_min": -1.25, "imag_span": 2.5,
        },
        "coordinate_rule": "pixel/(dimension-1), double precision",
        "escape_radius_squared": 4.0,
        "inside_value": 255,
        "pixel_sha256": pixel_sha,
    }
    model_path = args.output_dir / f"mandelbrot-model-{args.label}.json"
    descriptor_bytes = write_json(model_path, model)

    # Decode from the persisted model descriptor, not from live parameters.
    loaded_model = json.loads(model_path.read_text(encoding="utf-8"))
    reconstructed = render_mandelbrot(
        render,
        loaded_model["width"],
        loaded_model["height"],
        loaded_model["max_iterations"],
    )
    reconstructed_sha = sha256_bytes(reconstructed.tobytes())
    exact_8k = reconstructed_sha == loaded_model["pixel_sha256"] == pixel_sha
    if not exact_8k:
        raise AssertionError("algorithm descriptor did not reproduce the 8K image exactly")

    png_path = args.output_dir / f"mandelbrot-8k-{args.label}.png"
    png_bytes = save_gray_png(png_path, pixels)
    kernel_source_bytes = args.kernel_source.stat().st_size

    fractal = run_fractal_image_test(args.input_image, args.output_dir, args.label)
    report = {
        "schema_version": 1,
        "label": args.label,
        "architecture": platform.machine(),
        "mandelbrot_8k": {
            "width": EIGHT_K_WIDTH,
            "height": EIGHT_K_HEIGHT,
            "pixels": RAW_8K_BYTES,
            "raw_grayscale_bytes": RAW_8K_BYTES,
            "png_bytes": png_bytes,
            "algorithm_descriptor_bytes": descriptor_bytes,
            "shared_decoder_source_bytes": kernel_source_bytes,
            "descriptor_plus_decoder_source_bytes": descriptor_bytes + kernel_source_bytes,
            "model_to_raw_ratio": RAW_8K_BYTES / descriptor_bytes,
            "model_plus_shared_source_to_raw_ratio": RAW_8K_BYTES / (descriptor_bytes + kernel_source_bytes),
            "render_seconds": round(render_seconds, 6),
            "pixel_sha256": pixel_sha,
            "reconstructed_sha256": reconstructed_sha,
            "matches_previous_distributed_8k": exact_8k,
            "previous_distributed_pixel_sha256": PREVIOUS_DISTRIBUTED_8K_SHA256,
            "png_file": png_path.name,
            "model_file": model_path.name,
        },
        "real_image_inverse_fractal": fractal,
    }
    report_path = args.output_dir / f"fractal-report-{args.label}.json"
    write_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
