"""Load and verify captured SmolLM2 layer-15 projection activations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ACTIVATION_EXPERIMENT = "pass44_smollm2_layer15_forward_activations"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_projection_activations(
    activation_dir: Path,
    projection: str,
    input_width: int,
    *,
    expected_model_revision: str,
    expected_model_file_sha256: str,
) -> tuple[np.ndarray, dict]:
    """Load a projection's real inputs and bind them to the sampled weight revision."""
    manifest_path = activation_dir / "manifest.json"
    arrays_path = activation_dir / "activations.npz"
    if not manifest_path.is_file() or not arrays_path.is_file():
        raise FileNotFoundError(
            f"activation data must contain {manifest_path.name} and {arrays_path.name}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("experiment") != ACTIVATION_EXPERIMENT:
        raise ValueError("unrecognized activation dataset experiment")
    if manifest.get("model_revision") != expected_model_revision:
        raise ValueError("activation model revision does not match sampled weights")
    if manifest.get("model_file_sha256") != expected_model_file_sha256:
        raise ValueError("activation model-file checksum does not match sampled weights")
    if int(manifest.get("layer_index", -1)) != 15:
        raise ValueError("activation dataset was not captured from layer 15")
    expected_sha = manifest.get("activation_file_sha256")
    actual_sha = sha256_file(arrays_path)
    if not isinstance(expected_sha, str) or actual_sha != expected_sha:
        raise ValueError("activation NPZ checksum mismatch")
    if projection not in manifest.get("projections", {}):
        raise KeyError(f"activation manifest has no {projection!r} projection")

    with np.load(arrays_path, allow_pickle=False) as archive:
        if projection not in archive.files:
            raise KeyError(f"activation NPZ has no {projection!r} array")
        inputs = np.asarray(archive[projection], dtype=np.float32)

    metadata = manifest["projections"][projection]
    if inputs.ndim != 2 or inputs.shape[0] < 1 or inputs.shape[1] != input_width:
        raise ValueError(
            f"{projection} activation shape {inputs.shape} is incompatible with input width {input_width}"
        )
    if list(inputs.shape) != metadata.get("shape"):
        raise ValueError("activation array shape does not match manifest metadata")
    if not np.isfinite(inputs).all():
        raise ValueError("activation dataset contains non-finite values")
    return inputs, manifest
