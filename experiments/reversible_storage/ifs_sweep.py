#!/usr/bin/env python3
"""Sweep inverse-fractal model parameters and store the best exact bundle in a tape volume."""
from __future__ import annotations
import argparse, hashlib, io, json, platform, sys, time, zlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
FRACTAL_DIR = HERE.parent / "fractal_storage"
sys.path.insert(0, str(FRACTAL_DIR))
sys.path.insert(0, str(HERE))
from fractal_model_storage import decode_fractal_ifs, encode_fractal_ifs, psnr, sha256_bytes
from tape_volume import TapeVolume

def shannon_entropy(values: np.ndarray) -> float:
    counts = np.unique(values, return_counts=True)[1].astype(np.float64)
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))

def png_bytes(pixels: np.ndarray) -> bytes:
    stream = io.BytesIO()
    Image.fromarray(np.asarray(pixels, dtype=np.uint8), mode="L").save(
        stream, format="PNG", optimize=False, compress_level=6
    )
    return stream.getvalue()

def evaluate(source: np.ndarray, block: int, iterations: int) -> dict:
    started = time.perf_counter()
    model = encode_fractal_ifs(source, block=block, step=8, iterations=iterations, initial=128)
    encode_seconds = time.perf_counter() - started
    started = time.perf_counter()
    decoded = decode_fractal_ifs(model)
    decode_seconds = time.perf_counter() - started
    residual = source.astype(np.int16) - decoded.astype(np.int16)
    residual_raw = residual.astype("<i2", copy=False).tobytes()
    residual_z = zlib.compress(residual_raw, level=9)
    model_z = zlib.compress(model, level=9)
    model_codec = "zlib" if len(model_z) < len(model) else "raw"
    stored_model = model_z if model_codec == "zlib" else model
    exact_bundle_bytes = 12 + len(stored_model) + len(residual_z)
    restored = decoded.astype(np.int16) + np.frombuffer(
        zlib.decompress(residual_z), dtype="<i2"
    ).reshape(source.shape)
    exact = np.array_equal(restored, source)
    if not exact:
        raise AssertionError("exact residual failed to restore source")
    mse, mae, quality = psnr(source, decoded)
    return {
        "block": block, "domain_block": block * 2, "domain_step": 8,
        "iterations": iterations,
        "range_records": (source.shape[0] // block) * (source.shape[1] // block),
        "model_bytes": len(model), "model_sha256": sha256_bytes(model),
        "model_compressed_bytes": len(model_z), "model_codec": model_codec,
        "stored_model_bytes": len(stored_model),
        "residual_raw_bytes": len(residual_raw),
        "residual_compressed_bytes": len(residual_z),
        "exact_bundle_bytes": exact_bundle_bytes, "exact_roundtrip": bool(exact),
        "reconstructed_sha256": sha256_bytes(decoded.tobytes()),
        "exact_sha256": sha256_bytes(np.asarray(restored, dtype=np.uint8).tobytes()),
        "mse": mse, "mae": mae, "psnr_db": quality,
        "residual_entropy_bits_per_symbol": shannon_entropy(residual),
        "encode_seconds": round(encode_seconds, 6), "decode_seconds": round(decode_seconds, 6),
        "_model_payload": stored_model, "_residual_payload": residual_z,
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-image", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    original = Image.open(args.input_image)
    gray = ImageOps.fit(original.convert("L"), (128, 128),
        method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    source = np.asarray(gray, dtype=np.uint8).copy()
    source_raw = source.tobytes()
    source_sha = hashlib.sha256(source_raw).hexdigest()
    raw_z, png = zlib.compress(source_raw, level=9), png_bytes(source)
    Image.fromarray(source, mode="L").save(args.output_dir / "source-128.png", compress_level=6)

    results = []
    for block in (4, 8, 16):
        for iterations in (4, 8, 12, 24):
            item = evaluate(source, block, iterations)
            results.append(item)
            print("IFS_SWEEP " + json.dumps({
                key: value for key, value in item.items() if not key.startswith("_")
            }, sort_keys=True), flush=True)

    best = min(results, key=lambda item: item["exact_bundle_bytes"])
    volume_path = args.output_dir / "best-exact-volume.mfv"
    if volume_path.exists():
        volume_path.unlink()
    volume = TapeVolume(volume_path, create=True)
    manifest = {
        "format": "matrixflow-reversible-storage-volume", "version": 1,
        "source_dimensions": [128, 128], "source_sha256": source_sha,
        "source_pixel_bytes": len(source_raw),
        "prediction": "block IFS with exact signed residual",
        "block": best["block"], "iterations": best["iterations"],
        "model_codec": best["model_codec"], "residual_codec": "zlib-9-little-endian-int16",
        "model_sha256": best["model_sha256"], "exact_sha256": best["exact_sha256"],
    }
    volume.append((0, 0, 0, 0, 0, 3), 3,
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    volume.append((0, 0, 0, best["block"], best["iterations"], 1), 1, best["_model_payload"])
    volume.append((0, 0, 0, best["block"], best["iterations"], 2), 2, best["_residual_payload"])
    scanned = volume.scan()
    assert scanned["record_count"] == 3 and not scanned["errors"] and not scanned["incomplete_tail"]
    reverse = volume.reverse_read()
    assert [entry[0]["kind"] for entry in reverse] == [2, 1, 3]
    payloads = {record["kind"]: payload for record, payload in reverse}
    stored_model = payloads[1]
    model = zlib.decompress(stored_model) if best["model_codec"] == "zlib" else stored_model
    decoded = decode_fractal_ifs(model)
    residual = np.frombuffer(zlib.decompress(payloads[2]), dtype="<i2").reshape(source.shape)
    restored = (decoded.astype(np.int16) + residual).astype(np.uint8)
    if not np.array_equal(restored, source):
        raise AssertionError("volume readback did not reconstruct exact source")
    if hashlib.sha256(restored.tobytes()).hexdigest() != source_sha:
        raise AssertionError("volume readback hash mismatch")

    torn_path = args.output_dir / "torn-volume-recovery.mfv"
    torn_path.write_bytes(volume_path.read_bytes())
    with torn_path.open("ab") as handle:
        handle.write(b"MFR1" + b"\x00" * 23 + b"partial")
    torn_volume = TapeVolume(torn_path)
    torn_before = torn_volume.scan()
    torn_size_before = torn_path.stat().st_size
    recovered = torn_volume.recover(truncate_incomplete_tail=True)
    assert torn_before["record_count"] == 3 and torn_before["incomplete_tail"]
    assert recovered["record_count"] == 3 and not recovered["incomplete_tail"]

    volume_bytes = volume_path.stat().st_size
    clean_results = [{key: value for key, value in item.items() if not key.startswith("_")}
                     for item in results]
    for item in clean_results:
        item["exact_bundle_vs_raw_zlib"] = item["exact_bundle_bytes"] / len(raw_z)
        item["exact_bundle_vs_png"] = item["exact_bundle_bytes"] / len(png)
        item["raw_to_exact_bundle_ratio"] = len(source_raw) / item["exact_bundle_bytes"]
    report = {
        "schema_version": 1, "label": args.label, "architecture": platform.machine(),
        "source": {"file": args.input_image.name, "dimensions": [128, 128],
            "pixel_bytes": len(source_raw), "pixel_sha256": source_sha,
            "raw_zlib_bytes": len(raw_z), "png_bytes": len(png)},
        "sweep": clean_results,
        "selected": {"block": best["block"], "iterations": best["iterations"],
            "exact_bundle_bytes": best["exact_bundle_bytes"],
            "raw_to_exact_bundle_ratio": len(source_raw) / best["exact_bundle_bytes"],
            "exact_bundle_vs_raw_zlib": best["exact_bundle_bytes"] / len(raw_z),
            "exact_bundle_vs_png": best["exact_bundle_bytes"] / len(png),
            "model_codec": best["model_codec"], "exact_roundtrip": True,
            "exact_sha256": best["exact_sha256"]},
        "volume": {"format": "MFVOL1", "record_count": scanned["record_count"],
            "record_kinds_forward": [r["kind"] for r in scanned["records"]],
            "record_kinds_reverse": [r["kind"] for r, _ in reverse],
            "bytes": volume_bytes,
            "sha256": hashlib.sha256(volume_path.read_bytes()).hexdigest(),
            "protected_ratio_including_volume_overhead": len(source_raw) / volume_bytes,
            "readback_exact": True, "torn_tail_recovery": True,
            "torn_tail_bytes_removed": torn_size_before - recovered["valid_end"]},
    }
    report_path = args.output_dir / ("reversible-storage-report-" + args.label + ".json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "best-model.bin").write_bytes(best["_model_payload"])
    (args.output_dir / "best-residual.zlib").write_bytes(best["_residual_payload"])
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)

if __name__ == "__main__":
    main()
