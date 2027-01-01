"""Validated, immutable metadata for Hypercloud model artifacts.

This module handles metadata only. It never downloads models, executes model
code, loads weights, or stores provider credentials.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping

_SCHEMA_VERSION = 1
_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}$")
_REVISION = re.compile(r"^[0-9a-fA-F]{40,64}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ARCHITECTURES = {"x86_64", "aarch64"}
_FORMATS = {"gguf", "safetensors"}
_RUNTIMES = {"llama.cpp", "transformers"}


class ManifestError(ValueError):
    """Raised when a model manifest is incomplete or unsafe."""


_REQUIRED = {
    "model_id", "source_repo", "revision", "model_format", "quantization",
    "sha256", "size_bytes", "runtime", "runtime_version", "tokenizer",
    "chat_template_sha256", "context_length", "memory_bytes",
    "architectures", "license",
}
_ALLOWED = _REQUIRED | {"schema_version", "runtime_features"}


def _text(value: Any, field: str, maximum: int = 512) -> str:
    if not isinstance(value, str):
        raise ManifestError(f"{field} must be a string")
    value = value.strip()
    if not value or len(value) > maximum or any(ord(c) < 32 for c in value):
        raise ManifestError(f"{field} must be non-empty printable text <= {maximum} chars")
    return value


def validate_manifest(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return a normalized JSON-compatible manifest."""
    if not isinstance(value, Mapping):
        raise ManifestError("manifest must be an object")
    unknown = set(value) - _ALLOWED
    missing = _REQUIRED - set(value)
    if unknown:
        raise ManifestError("unknown manifest fields: " + ", ".join(sorted(unknown)))
    if missing:
        raise ManifestError("missing manifest fields: " + ", ".join(sorted(missing)))

    schema_version = value.get("schema_version", _SCHEMA_VERSION)
    if schema_version != _SCHEMA_VERSION:
        raise ManifestError("unsupported schema_version")

    model_id = _text(value["model_id"], "model_id", 256)
    if not _MODEL_ID.fullmatch(model_id):
        raise ManifestError("model_id contains unsupported characters")

    source_repo = _text(value["source_repo"], "source_repo", 256)
    if "/" not in source_repo or source_repo.startswith("/") or ".." in source_repo:
        raise ManifestError("source_repo must be an owner/repository identifier")

    revision = _text(value["revision"], "revision", 64)
    if not _REVISION.fullmatch(revision):
        raise ManifestError("revision must be an immutable 40-64 character commit SHA")

    model_format = _text(value["model_format"], "model_format", 32).lower()
    if model_format not in _FORMATS:
        raise ManifestError("model_format must be gguf or safetensors")

    quantization = _text(value["quantization"], "quantization", 64)
    digest = _text(value["sha256"], "sha256", 64)
    if not _SHA256.fullmatch(digest):
        raise ManifestError("sha256 must be 64 lowercase hexadecimal characters")

    size_bytes = value["size_bytes"]
    memory_bytes = value["memory_bytes"]
    context_length = value["context_length"]
    for field, number, maximum in (
        ("size_bytes", size_bytes, 2**50),
        ("memory_bytes", memory_bytes, 2**50),
        ("context_length", context_length, 2**24),
    ):
        if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= maximum:
            raise ManifestError(f"{field} must be an integer in range 1..{maximum}")

    runtime = _text(value["runtime"], "runtime", 32)
    if runtime not in _RUNTIMES:
        raise ManifestError("unsupported runtime")
    runtime_version = _text(value["runtime_version"], "runtime_version", 128)
    tokenizer = _text(value["tokenizer"], "tokenizer", 256)
    template_digest = _text(value["chat_template_sha256"], "chat_template_sha256", 64)
    if not _SHA256.fullmatch(template_digest):
        raise ManifestError("chat_template_sha256 must be 64 lowercase hexadecimal characters")

    architectures = value["architectures"]
    if not isinstance(architectures, list) or not architectures:
        raise ManifestError("architectures must be a non-empty list")
    if any(not isinstance(item, str) or item not in _ARCHITECTURES for item in architectures):
        raise ManifestError("architectures may contain only x86_64 and aarch64")
    if len(set(architectures)) != len(architectures):
        raise ManifestError("architectures must not contain duplicates")

    license_name = _text(value["license"], "license", 128)
    features = value.get("runtime_features", [])
    if not isinstance(features, list) or any(
        not isinstance(item, str) or not item or len(item) > 128 for item in features
    ):
        raise ManifestError("runtime_features must be a list of non-empty strings")

    return {
        "schema_version": _SCHEMA_VERSION,
        "model_id": model_id,
        "source_repo": source_repo,
        "revision": revision.lower(),
        "model_format": model_format,
        "quantization": quantization,
        "sha256": digest,
        "size_bytes": size_bytes,
        "runtime": runtime,
        "runtime_version": runtime_version,
        "tokenizer": tokenizer,
        "chat_template_sha256": template_digest,
        "context_length": context_length,
        "memory_bytes": memory_bytes,
        "architectures": sorted(architectures),
        "license": license_name,
        "runtime_features": sorted(set(features)),
    }


def verify_artifact(path: str, manifest: Mapping[str, Any], chunk_size: int = 1024 * 1024) -> dict[str, Any]:
    """Stream-verify a local model artifact against a validated manifest."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or not 4096 <= chunk_size <= 16 * 1024 * 1024:
        raise ValueError("chunk_size must be between 4 KiB and 16 MiB")
    normalized = validate_manifest(manifest)
    digest = hashlib.sha256()
    total = 0
    with open(path, "rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > normalized["size_bytes"]:
                raise ManifestError("artifact is larger than its declared size")
            digest.update(chunk)
    actual = digest.hexdigest()
    if total != normalized["size_bytes"]:
        raise ManifestError("artifact size does not match manifest")
    if actual != normalized["sha256"]:
        raise ManifestError("artifact SHA-256 does not match manifest")
    return {"verified": True, "size_bytes": total, "sha256": actual,
            "model_id": normalized["model_id"], "revision": normalized["revision"]}
