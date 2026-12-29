#!/usr/bin/env python3
"""Compare reversible 5/3 wavelet coefficient coders on unknown and generated images."""
from __future__ import annotations
import argparse, hashlib, io, json, platform, sys, time, zlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
FRACTAL_DIR = HERE.parent / "fractal_storage"
sys.path.insert(0, str(FRACTAL_DIR))
sys.path.insert(0, str(HERE))
from fractal_model_storage import load_kernel, render_mandelbrot
from reversible_wavelet import forward53_2d, inverse53_2d, zigzag_varint_encode, zigzag_varint_decode

HEADER = 12
CODEC_IDS = {"zlib-int16": 1, "zlib-byte-shuffle-int16": 2, "zlib-zigzag-varint": 3}

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def image_png(pixels: np.ndarray) -> bytes:
    stream = io.BytesIO()
    Image.fromarray(np.asarray(pixels, dtype=np.uint8), mode="L").save(
        stream, format="PNG", optimize=False, compress_level=6
    )
    return stream.getvalue()

def byte_shuffle(raw: bytes) -> bytes:
    return raw[0::2] + raw[1::2]

def byte_unshuffle(raw: bytes) -> bytes:
    if len(raw) % 2:
        raise ValueError("shuffled int16 stream has odd byte count")
    half = len(raw) // 2
    output = bytearray(len(raw))
    output[0::2], output[1::2] = raw[:half], raw[half:]
    return bytes(output)

def codec_roundtrip(coefficients: np.ndarray, codec: str) -> tuple[bytes, np.ndarray]:
    if np.min(coefficients) < -32768 or np.max(coefficients) > 32767:
        raise OverflowError("5/3 coefficients exceed signed 16-bit test codec")
    if codec == "zlib-int16":
        encoded = coefficients.astype("<i2", copy=False).tobytes()
        compressed = zlib.compress(encoded, level=9)
        restored = np.frombuffer(zlib.decompress(compressed), dtype="<i2")
    elif codec == "zlib-byte-shuffle-int16":
        raw = coefficients.astype("<i2", copy=False).tobytes()
        compressed = zlib.compress(byte_shuffle(raw), level=9)
        restored = np.frombuffer(byte_unshuffle(zlib.decompress(compressed)), dtype="<i2")
    elif codec == "zlib-zigzag-varint":
        encoded = zigzag_varint_encode(coefficients)
        compressed = zlib.compress(encoded, level=9)
        restored = zigzag_varint_decode(zlib.decompress(compressed), coefficients.size)
    else:
        raise ValueError("unknown coefficient codec")
    return compressed, restored.astype(np.int32).reshape(coefficients.shape)

def evaluate_dataset(name: str, pixels: np.ndarray) -> dict:
    source = np.asarray(pixels, dtype=np.uint8)
    raw = source.tobytes()
    raw_z = zlib.compress(raw, level=9)
    png = image_png(source)
    results = []
    for levels in (1, 2, 3, 4):
        started = time.perf_counter()
        coefficients = forward53_2d(source.astype(np.int32), levels)
        forward_seconds = time.perf_counter() - started
        coeff_sha = sha(coefficients.astype("<i4", copy=False).tobytes())
        coeff_min, coeff_max = int(coefficients.min()), int(coefficients.max())
        for codec in CODEC_IDS:
            compressed, decoded_coefficients = codec_roundtrip(coefficients, codec)
            started = time.perf_counter()
            restored = inverse53_2d(decoded_coefficients, levels)
            inverse_seconds = time.perf_counter() - started
            restored_bytes = restored.astype(np.uint8).tobytes()
            exact = restored_bytes == raw
            if not exact:
                raise AssertionError("%s/%s failed exact inverse reconstruction" % (name, codec))
            result = {
                "levels": levels, "codec": codec, "codec_id": CODEC_IDS[codec],
                "coefficient_count": int(coefficients.size),
                "coefficient_min": coeff_min, "coefficient_max": coeff_max,
                "coefficient_sha256": coeff_sha,
                "encoded_payload_bytes": (
                    coefficients.size * 2 if codec != "zlib-zigzag-varint"
                    else len(zigzag_varint_encode(coefficients))
                ),
                "compressed_payload_bytes": len(compressed),
                "container_bytes": HEADER + len(compressed),
                "exact_roundtrip": exact,
                "reconstructed_sha256": sha(restored_bytes),
                "container_vs_raw_zlib": (HEADER + len(compressed)) / len(raw_z),
                "container_vs_png": (HEADER + len(compressed)) / len(png),
                "raw_to_container_ratio": len(raw) / (HEADER + len(compressed)),
                "forward_seconds": round(forward_seconds, 6),
                "inverse_seconds": round(inverse_seconds, 6),
            }
            results.append(result)
            print("WAVELET_SWEEP " + json.dumps(
                {"dataset": name, **result}, sort_keys=True
            ), flush=True)
    best = min(results, key=lambda item: item["container_bytes"])
    return {
        "source": {
            "dimensions": list(source.shape[::-1]), "pixel_bytes": len(raw),
            "pixel_sha256": sha(raw), "raw_zlib_bytes": len(raw_z), "png_bytes": len(png),
        },
        "sweep": results,
        "best": best,
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-image", required=True, type=Path)
    parser.add_argument("--kernel-library", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    original = Image.open(args.input_image)
    gray = ImageOps.fit(original.convert("L"), (128, 128),
        method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    architecture = np.asarray(gray, dtype=np.uint8).copy()
    renderer = load_kernel(args.kernel_library)
    mandelbrot = render_mandelbrot(renderer, 128, 128, 254)

    datasets = {
        "architecture-image": evaluate_dataset("architecture-image", architecture),
        "mandelbrot-128": evaluate_dataset("mandelbrot-128", mandelbrot),
    }
    report = {
        "schema_version": 1, "label": args.label, "architecture": platform.machine(),
        "datasets": datasets,
    }
    report_path = args.output_dir / ("wavelet-report-" + args.label + ".json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)

if __name__ == "__main__":
    main()
