#!/usr/bin/env python3
"""Measure whether reversible FP4-state lattice mixing improves image compression."""
from __future__ import annotations
import argparse, bz2, hashlib, json, lzma, platform, sys, time, zlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
FRACTAL_DIR = HERE.parent / "fractal_storage"
sys.path.insert(0, str(FRACTAL_DIR))
sys.path.insert(0, str(HERE))
from fractal_model_storage import load_kernel, render_mandelbrot
from fp4_state_lattice_codec import encode_image, decode_image

HEADER_BYTES = 16
VARIANTS = {
    "none": (),
    "xy": (0, 1),
    "yx": (1, 0),
    "xyz": (0, 1, 2),
    "zyx": (2, 1, 0),
}
CODECS = ("zlib-9", "bz2-9", "lzma-6")

def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def png_size(pixels: np.ndarray) -> int:
    import io
    stream = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(stream, format="PNG", optimize=False, compress_level=6)
    return len(stream.getvalue())

def compress(payload: bytes, codec: str) -> bytes:
    if codec == "zlib-9":
        return zlib.compress(payload, level=9)
    if codec == "bz2-9":
        return bz2.compress(payload, compresslevel=9)
    if codec == "lzma-6":
        return lzma.compress(payload, preset=6)
    raise ValueError("unsupported codec")

def decompress(payload: bytes, codec: str) -> bytes:
    if codec == "zlib-9":
        return zlib.decompress(payload)
    if codec == "bz2-9":
        return bz2.decompress(payload)
    if codec == "lzma-6":
        return lzma.decompress(payload)
    raise ValueError("unsupported codec")

def evaluate(name: str, pixels: np.ndarray) -> dict:
    raw = pixels.tobytes()
    raw_hash = digest(raw)
    png_bytes = png_size(pixels)
    baseline = {}
    for codec in CODECS:
        compressed = compress(raw, codec)
        if decompress(compressed, codec) != raw:
            raise AssertionError("raw baseline codec failed round trip")
        baseline[codec] = {
            "payload_bytes": len(compressed),
            "container_bytes": HEADER_BYTES + len(compressed),
            "container_sha256": digest(compressed),
        }
    records = []
    for variant, axes in VARIANTS.items():
        started = time.perf_counter()
        encoded = encode_image(pixels, axes)
        encode_seconds = time.perf_counter() - started
        packed_hash = digest(encoded)
        for codec in CODECS:
            started = time.perf_counter()
            compressed = compress(encoded, codec)
            codec_seconds = time.perf_counter() - started
            restored_payload = decompress(compressed, codec)
            if restored_payload != encoded:
                raise AssertionError("%s/%s compressed nibble stream changed" % (variant, codec))
            restored = decode_image(restored_payload, pixels.shape, axes)
            exact = np.array_equal(restored, pixels)
            if not exact:
                raise AssertionError("%s/%s failed exact reconstruction" % (variant, codec))
            container_bytes = HEADER_BYTES + len(compressed)
            result = {
                "variant": variant, "axes": list(axes), "codec": codec,
                "packed_bytes": len(encoded), "packed_sha256": packed_hash,
                "compressed_bytes": len(compressed), "container_bytes": container_bytes,
                "container_vs_same_codec_raw": container_bytes / baseline[codec]["container_bytes"],
                "container_vs_png": container_bytes / png_bytes,
                "raw_to_container_ratio": len(raw) / container_bytes,
                "exact_roundtrip": exact,
                "reconstructed_sha256": raw_hash,
                "encode_seconds": round(encode_seconds, 6),
                "codec_seconds": round(codec_seconds, 6),
            }
            records.append(result)
            print("FP4_LATTICE_SWEEP " + json.dumps(
                {"dataset": name, **result}, sort_keys=True
            ), flush=True)
    best = min(records, key=lambda x: x["container_bytes"])
    return {
        "source": {
            "dimensions": list(pixels.shape[::-1]), "pixel_bytes": len(raw),
            "pixel_sha256": raw_hash, "png_bytes": png_bytes,
            "raw_baselines": baseline,
        },
        "sweep": records,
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

    gray = ImageOps.fit(Image.open(args.input_image).convert("L"), (128, 128),
        method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    architecture = np.asarray(gray, dtype=np.uint8).copy()
    renderer = load_kernel(args.kernel_library)
    mandelbrot = render_mandelbrot(renderer, 128, 128, 254)

    report = {
        "schema_version": 1, "label": args.label, "architecture": platform.machine(),
        "transform_definition": "16-symbol state alphabet; f(v)=(5v+3) mod 16; byte split into low/high nibbles; axes are reversible triangular shears",
        "datasets": {
            "architecture-image": evaluate("architecture-image", architecture),
            "mandelbrot-128": evaluate("mandelbrot-128", mandelbrot),
        },
    }
    path = args.output_dir / ("fp4-lattice-report-" + args.label + ".json")
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)

if __name__ == "__main__":
    main()
