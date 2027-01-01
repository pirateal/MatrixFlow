#!/usr/bin/env python3
"""Hugging Face model-file acquisition into the MatrixFlow swarm cache.

Upstream model bytes stream directly into a selected storage worker. The
controller does not need to hold the full model file on its own disk.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

from storage_service import (
    DistributedStorageVolume,
    IntegrityError,
    StorageClient,
    StorageProtocolError,
    StorageRemoteError,
    replicate_blob,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REPO_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")


@dataclass(frozen=True)
class HuggingFaceModelFile:
    """One file inside a Hugging Face model repository revision."""

    repository: str
    revision: str
    filename: str
    expected_sha256: str | None = None

    def __post_init__(self):
        parts = self.repository.split("/")
        if len(parts) != 2 or not all(_REPO_PART_RE.fullmatch(p) for p in parts):
            raise ValueError("repository must be a Hugging Face namespace/model identifier")
        if (not isinstance(self.revision, str) or not self.revision
                or len(self.revision) > 160
                or any(ch.isspace() or ord(ch) < 32 for ch in self.revision)
                or any(p in {"", ".", ".."} for p in self.revision.split("/"))):
            raise ValueError("revision must be a safe non-empty branch, tag or commit identifier")
        if not isinstance(self.filename, str) or not self.filename or self.filename.startswith("/"):
            raise ValueError("filename must be a relative repository path")
        if any(part in {"", ".", ".."} for part in self.filename.split("/")):
            raise ValueError("filename contains an unsafe path component")
        if self.expected_sha256 is not None and not _SHA256_RE.fullmatch(self.expected_sha256):
            raise ValueError("expected_sha256 must be lowercase SHA-256 hex")

    @property
    def blob_id(self) -> str:
        identity = json.dumps(
            [self.repository, self.revision, self.filename],
            ensure_ascii=True, separators=(",", ":"),
        ).encode("utf-8")
        return "hf-" + hashlib.sha256(identity).hexdigest()

    @property
    def resolve_url(self) -> str:
        repo = "/".join(quote(part, safe="") for part in self.repository.split("/"))
        revision = quote(self.revision, safe="")
        filename = "/".join(quote(part, safe="") for part in self.filename.split("/"))
        return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}?download=true"

    @property
    def metadata(self) -> dict:
        # Never put access tokens, signed URLs or request headers in cache metadata.
        return {
            "kind": "model-file",
            "provider": "huggingface",
            "repository": self.repository,
            "revision": self.revision,
            "filename": self.filename,
        }


class ModelCacheGateway:
    """Stream upstream model files into a replicated MatrixFlow file volume."""

    def __init__(self, volume: DistributedStorageVolume, opener=None):
        self.volume = volume
        self._opener = opener or urllib.request.urlopen

    def _placements(
        self, primary_node: str, replica_nodes: list[str] | None,
    ) -> list[str]:
        if primary_node not in self.volume.nodes:
            raise KeyError(primary_node)
        if replica_nodes is None:
            replica_nodes = [name for name in self.volume.nodes if name != primary_node]
            replica_nodes = replica_nodes[: self.volume.replica_count - 1]
        if len(replica_nodes) != self.volume.replica_count - 1:
            raise ValueError("replica_nodes must contain replica_count - 1 workers")
        if (primary_node in replica_nodes
                or len(set(replica_nodes)) != len(replica_nodes)):
            raise ValueError("storage placements must be unique")
        if any(name not in self.volume.nodes for name in replica_nodes):
            raise KeyError("unknown storage replica")
        return [primary_node, *replica_nodes]

    @staticmethod
    def _response_size(response) -> int:
        headers = getattr(response, "headers", None)
        raw = headers.get("Content-Length") if headers is not None else None
        try:
            size = int(raw)
        except (TypeError, ValueError) as exc:
            raise StorageProtocolError(
                "upstream model response must provide a valid Content-Length"
            ) from exc
        if size <= 0:
            raise StorageProtocolError("upstream model file is empty")
        return size

    @staticmethod
    def _response_sha256(response, requested: str | None) -> str | None:
        headers = getattr(response, "headers", None)
        linked = headers.get("X-Linked-ETag") if headers is not None else None
        if isinstance(linked, str):
            linked = linked.strip().strip('"')
            if not _SHA256_RE.fullmatch(linked):
                linked = None
        if requested and linked and requested != linked:
            raise IntegrityError("Hugging Face linked digest differs from requested SHA-256")
        return requested or linked

    def _reuse_cached(
        self, spec: HuggingFaceModelFile, placements: list[str],
    ) -> dict | None:
        for source_node in placements:
            client = self.volume.nodes[source_node]
            try:
                head = client.head(spec.blob_id)
            except StorageRemoteError as exc:
                if "KeyError" in str(exc):
                    continue
                raise
            metadata = head.get("metadata") or {}
            if metadata != spec.metadata:
                raise IntegrityError(
                    f"cached model identity collision for {spec.repository}/{spec.filename}"
                )
            if not head.get("complete"):
                continue
            verified = client.verify(spec.blob_id)
            if not verified.get("verified"):
                raise IntegrityError("cached model did not pass node verification")
            acknowledgements = []
            for target_node in placements:
                if target_node == source_node:
                    continue
                acknowledgements.append(
                    replicate_blob(client, self.volume.nodes[target_node], spec.blob_id)
                )
            return {
                "blob_id": spec.blob_id,
                "provider": "huggingface",
                "repository": spec.repository,
                "revision": spec.revision,
                "filename": spec.filename,
                "size_bytes": verified["size_bytes"],
                "sha256": verified["sha256"],
                "primary_node": placements[0],
                "source_node": source_node,
                "replica_nodes": [n for n in placements if n != source_node],
                "replica_acknowledgements": acknowledgements,
                "already_cached": True,
            }
        return None

    def cache_response(
        self, spec: HuggingFaceModelFile, response,
        primary_node: str, replica_nodes: list[str] | None = None,
        chunk_size: int = 8 * 1024 * 1024,
    ) -> dict:
        """Store an already-open HTTP response; useful for tests and provider adapters."""
        placements = self._placements(primary_node, replica_nodes)
        total_size = self._response_size(response)
        expected_sha = self._response_sha256(response, spec.expected_sha256)
        primary = self.volume.nodes[primary_node]
        uploaded = primary.upload_stream(
            response, spec.blob_id, spec.filename, total_size,
            metadata=spec.metadata, chunk_size=chunk_size,
            expected_sha256=expected_sha,
        )
        verified = uploaded["verification"]
        acknowledgements = [
            replicate_blob(primary, self.volume.nodes[node], spec.blob_id)
            for node in placements[1:]
        ]
        return {
            "blob_id": spec.blob_id,
            "provider": "huggingface",
            "repository": spec.repository,
            "revision": spec.revision,
            "filename": spec.filename,
            "size_bytes": verified["size_bytes"],
            "sha256": verified["sha256"],
            "primary_node": primary_node,
            "source_node": primary_node,
            "replica_nodes": placements[1:],
            "replica_acknowledgements": acknowledgements,
            "uploaded_chunks": uploaded["uploaded_chunks"],
            "already_cached": uploaded["already_cached"],
        }

    def cache_file(
        self, spec: HuggingFaceModelFile, primary_node: str,
        replica_nodes: list[str] | None = None, chunk_size: int = 8 * 1024 * 1024,
        token_env: str = "HF_TOKEN", timeout: float = 120.0,
    ) -> dict:
        """Reuse a verified swarm copy or fetch the file directly from Hugging Face."""
        placements = self._placements(primary_node, replica_nodes)
        cached = self._reuse_cached(spec, placements)
        if cached is not None:
            return cached

        headers = {"User-Agent": "MatrixFlow-Model-Cache/1.0"}
        token = os.environ.get(token_env) if token_env else None
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(spec.resolve_url, headers=headers, method="GET")
        # Do not log the request, token, redirected URL or signed query parameters.
        with self._opener(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise StorageProtocolError(f"unexpected upstream HTTP status {status}")
            return self.cache_response(
                spec, response, primary_node, replica_nodes, chunk_size,
            )

    def materialize_file(
        self, spec: HuggingFaceModelFile, node_id: str,
    ) -> dict:
        """Make one verified cached model file available in a worker-local path."""
        client = self.volume.nodes.get(node_id)
        if client is None:
            raise KeyError(node_id)
        head = client.head(spec.blob_id)
        if not head.get("complete") or head.get("metadata") != spec.metadata:
            raise IntegrityError("worker does not hold the requested complete model file")
        result = client.materialize(spec.blob_id, spec.filename)
        if spec.expected_sha256 and result.get("sha256") != spec.expected_sha256:
            raise IntegrityError("materialized model SHA-256 differs from the requested digest")
        return result

    def materialize_model_files(
        self, cache_receipt: dict, node_id: str,
    ) -> dict:
        """Materialize every file in a cache_model_files receipt on one worker."""
        entries = cache_receipt.get("files")
        if not isinstance(entries, list) or not entries:
            raise ValueError("cache receipt must contain a non-empty files list")
        client = self.volume.nodes.get(node_id)
        if client is None:
            raise KeyError(node_id)
        results = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("model cache manifest contains an invalid file entry")
            blob_id = entry.get("blob_id")
            filename = entry.get("filename")
            expected_digest = entry.get("sha256")
            if (not isinstance(blob_id, str) or not isinstance(filename, str)
                    or not isinstance(expected_digest, str)
                    or not _SHA256_RE.fullmatch(expected_digest)):
                raise ValueError("model cache manifest file entry is incomplete")
            result = client.materialize(blob_id, filename)
            if result.get("sha256") != expected_digest:
                raise IntegrityError(f"materialized model file {filename} failed SHA-256")
            results.append(result)
        return {
            "node_id": node_id, "files": results,
            "file_count": len(results),
            "verified": all(item.get("verified") for item in results),
        }

    def cache_model_files(
        self, repository: str, revision: str, filenames: Iterable[str],
        primary_node: str, replica_nodes: list[str] | None = None,
        chunk_size: int = 8 * 1024 * 1024, token_env: str = "HF_TOKEN",
        timeout: float = 120.0,
    ) -> dict:
        """Cache selected shards/config files and publish a replicated model index."""
        placements = self._placements(primary_node, replica_nodes)
        entries = []
        for filename in filenames:
            spec = HuggingFaceModelFile(repository, revision, filename)
            result = self.cache_file(
                spec, primary_node, placements[1:], chunk_size, token_env, timeout,
            )
            entries.append({
                "filename": filename, "blob_id": result["blob_id"],
                "size_bytes": result["size_bytes"], "sha256": result["sha256"],
            })
        if not entries:
            raise ValueError("at least one model file must be selected")

        model_id = "hfmodel-" + hashlib.sha256(
            json.dumps([repository, revision], separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        model_manifest = {
            "format": "matrixflow-model-cache-v1",
            "provider": "huggingface",
            "repository": repository,
            "revision": revision,
            "files": entries,
        }
        encoded = json.dumps(
            model_manifest, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        with tempfile.TemporaryDirectory(prefix="matrixflow-model-index-") as tmp:
            path = Path(tmp) / "model-manifest.json"
            path.write_bytes(encoded)
            index_receipt = self.volume.upload_file(
                path, model_id, primary_node, placements[1:],
                metadata={
                    "kind": "model-manifest", "provider": "huggingface",
                    "repository": repository, "revision": revision,
                },
                chunk_size=min(chunk_size, 16 * 1024 * 1024),
            )
        return {
            "model_blob_id": model_id,
            "repository": repository,
            "revision": revision,
            "files": entries,
            "file_count": len(entries),
            "manifest_sha256": index_receipt["sha256"],
            "primary_node": primary_node,
            "replica_nodes": placements[1:],
        }
