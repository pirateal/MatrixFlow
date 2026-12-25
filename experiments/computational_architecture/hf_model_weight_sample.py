"""Download and extract a small real MLP weight sample from SmolLM2-135M.

The model revision is resolved once and pinned by its immutable commit SHA.
Only the model.safetensors file is downloaded. Three MLP matrices from the
middle layer are converted from BF16 to FP32 for reproducible CPU analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import ml_dtypes  # register BF16 with NumPy before safetensors decodes tensors
import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
MODEL_FILE = "model.safetensors"
LAYER_INDEX = 15
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_sample(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(MODEL_ID, revision="main")
    revision = str(info.sha)
    if len(revision) != 40:
        raise RuntimeError(f"Expected immutable 40-character HF revision, got {revision!r}")

    downloaded = Path(
        hf_hub_download(
            repo_id=MODEL_ID,
            filename=MODEL_FILE,
            revision=revision,
        )
    )
    model_sha256 = sha256_file(downloaded)

    arrays: dict[str, np.ndarray] = {}
    weight_metadata: dict[str, dict] = {}
    with safe_open(str(downloaded), framework="np", device="cpu") as handle:
        keys = set(handle.keys())
        for projection in PROJECTIONS:
            key = f"model.layers.{LAYER_INDEX}.mlp.{projection}.weight"
            if key not in keys:
                raise KeyError(f"Expected MLP tensor {key!r}; model keys did not contain it")
            source = np.asarray(handle.get_tensor(key))
            array = np.asarray(source, dtype=np.float32)
            if array.ndim != 2 or not np.isfinite(array).all():
                raise ValueError(f"Invalid source tensor {key}: shape={array.shape}, dtype={array.dtype}")
            arrays[projection] = array
            weight_metadata[projection] = {
                "key": key,
                "shape": list(array.shape),
                "source_dtype": str(source.dtype),
                "analysis_dtype": str(array.dtype),
                "elements": int(array.size),
            }

    sample_path = output_dir / "smollm2_mlp_layer15.npz"
    np.savez_compressed(sample_path, **arrays)
    manifest = {
        "model_id": MODEL_ID,
        "model_file": MODEL_FILE,
        "model_revision": revision,
        "model_file_sha256": model_sha256,
        "model_file_bytes": downloaded.stat().st_size,
        "model_license": "apache-2.0",
        "layer_index": LAYER_INDEX,
        "weights": weight_metadata,
        "conversion": "BF16 source values decoded to FP32 for analysis; no model inference or fine-tuning",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("model-sample"))
    args = parser.parse_args()
    manifest = prepare_sample(args.output_dir)
    print(json.dumps({
        "experiment": "pass41_hf_model_weight_sample",
        "model_id": manifest["model_id"],
        "model_revision": manifest["model_revision"],
        "model_file_sha256": manifest["model_file_sha256"],
        "model_file_bytes": manifest["model_file_bytes"],
        "layer_index": manifest["layer_index"],
        "weights": manifest["weights"],
        "sample_path": str(args.output_dir / "smollm2_mlp_layer15.npz"),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
