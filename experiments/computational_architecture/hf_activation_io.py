"""Load and verify captured SmolLM2 layer-15 projection activations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ACTIVATION_EXPERIMENTS = {
    "pass44_smollm2_layer15_forward_activations",
    "pass49_smollm2_layer15_balanced_activation_capture",
}
PASS44_SPLIT_METHOD = (
    "fixed disjoint prompt split; first two-thirds train, final one-third holdout"
)
PASS49_SPLIT_METHOD = (
    "balanced topic-group split; four training prompts and one holdout prompt per five-prompt domain group"
)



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
    if manifest.get("experiment") not in ACTIVATION_EXPERIMENTS:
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



def load_projection_activation_split(
    activation_dir: Path,
    projection: str,
    input_width: int,
    *,
    expected_model_revision: str,
    expected_model_file_sha256: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load disjoint prompt train/holdout activations for one projection."""
    _, manifest = load_projection_activations(
        activation_dir, projection, input_width,
        expected_model_revision=expected_model_revision,
        expected_model_file_sha256=expected_model_file_sha256,
    )
    split = manifest.get("prompt_split")
    if not isinstance(split, dict) or split.get("method") not in {
        PASS44_SPLIT_METHOD, PASS49_SPLIT_METHOD
    }:
        raise ValueError("activation manifest has no recognized train/holdout prompt split")
    metadata = split.get("projections", {}).get(projection)
    if not isinstance(metadata, dict):
        raise KeyError(f"activation split manifest has no {projection!r} split")

    with np.load(activation_dir / "activations.npz", allow_pickle=False) as archive:
        train_key, holdout_key = f"{projection}_train", f"{projection}_holdout"
        if train_key not in archive.files or holdout_key not in archive.files:
            raise KeyError(f"activation archive is missing {train_key!r} or {holdout_key!r}")
        train = np.asarray(archive[train_key], dtype=np.float32)
        holdout = np.asarray(archive[holdout_key], dtype=np.float32)

    if list(train.shape) != metadata.get("train_shape"):
        raise ValueError("training activation shape does not match manifest metadata")
    if list(holdout.shape) != metadata.get("holdout_shape"):
        raise ValueError("holdout activation shape does not match manifest metadata")
    if train.ndim != 2 or holdout.ndim != 2:
        raise ValueError("activation split arrays must be 2D")
    if train.shape[0] < 1 or holdout.shape[0] < 1:
        raise ValueError("activation train/holdout split must both be non-empty")
    if train.shape[1] != input_width or holdout.shape[1] != input_width:
        raise ValueError("activation split arrays have incompatible feature widths")
    if not np.isfinite(train).all() or not np.isfinite(holdout).all():
        raise ValueError("activation split contains non-finite values")
    train_indices = split.get("train_prompt_indices")
    holdout_indices = split.get("holdout_prompt_indices")
    if not isinstance(train_indices, list) or not isinstance(holdout_indices, list):
        raise ValueError("activation split prompt-index metadata is malformed")
    if not train_indices or not holdout_indices or set(train_indices) & set(holdout_indices):
        raise ValueError("activation prompt train/holdout indices must be disjoint and non-empty")
    return train, holdout, manifest
