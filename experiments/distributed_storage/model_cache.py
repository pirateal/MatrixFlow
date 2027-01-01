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
import urllib.error
import urllib.request
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Iterable, Mapping
from urllib.parse import quote, urlencode, urlsplit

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


class _SafeHubRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Drop bearer credentials whenever a Hub request redirects off-host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        original = urlsplit(req.full_url)
        redirected = urlsplit(newurl)
        if redirected.scheme.lower() != "https":
            raise urllib.error.HTTPError(
                newurl, code, "refusing non-HTTPS model download redirect", headers, fp,
            )
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result is not None and (
            redirected.netloc.lower() != original.netloc.lower()
        ):
            result.remove_header("Authorization")
        return result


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

    def __init__(
        self, volume: DistributedStorageVolume, opener=None, durable_store=None,
        cache_index=None,
    ):
        self.volume = volume
        self._opener = (
            opener if opener is not None
            else urllib.request.build_opener(_SafeHubRedirectHandler()).open
        )
        self.durable_store = durable_store
        self.cache_index = cache_index

    def _track_cache_receipt(self, receipt: dict) -> dict:
        if self.cache_index is not None:
            self.cache_index.register(receipt)
        return receipt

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
        source_node = None
        client = None
        verified = None
        for candidate in placements:
            candidate_client = self.volume.nodes[candidate]
            try:
                head = candidate_client.head(spec.blob_id)
            except StorageRemoteError as exc:
                if "KeyError" in str(exc):
                    continue
                raise
            if not head:
                continue
            metadata = head.get("metadata") or {}
            if metadata != spec.metadata:
                raise IntegrityError(
                    f"cached model identity collision for {spec.repository}/{spec.filename}"
                )
            if not head.get("complete"):
                continue
            candidate_verified = candidate_client.verify(spec.blob_id)
            if not candidate_verified.get("verified"):
                raise IntegrityError("cached model did not pass node verification")
            if (spec.expected_sha256
                    and candidate_verified.get("sha256") != spec.expected_sha256):
                raise IntegrityError("cached model digest does not match the upstream LFS SHA-256")
            source_node, client, verified = candidate, candidate_client, candidate_verified
            break

        # A whole runner cohort may have expired. Restore the immutable blob
        # from the controller-only durable object archive onto the new primary.
        if source_node is None and self.durable_store is not None:
            candidate = placements[0]
            candidate_client = self.volume.nodes[candidate]
            try:
                self.durable_store.restore_blob(candidate_client, spec.blob_id)
            except KeyError:
                return None
            head = candidate_client.head(spec.blob_id)
            if head.get("metadata") != spec.metadata or not head.get("complete"):
                raise IntegrityError("durable archive restored an unexpected model identity")
            candidate_verified = candidate_client.verify(spec.blob_id)
            if (not candidate_verified.get("verified")
                    or (spec.expected_sha256
                        and candidate_verified.get("sha256") != spec.expected_sha256)):
                raise IntegrityError("restored model file failed upstream digest verification")
            source_node, client, verified = candidate, candidate_client, candidate_verified

        if source_node is None:
            return None

        acknowledgements = []
        for target_node in placements:
            if target_node == source_node:
                continue
            acknowledgements.append(
                replicate_blob(client, self.volume.nodes[target_node], spec.blob_id)
            )
        archived = False
        if self.durable_store is not None:
            self.durable_store.archive_blob(client, spec.blob_id)
            archived = True
        return self._track_cache_receipt({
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
            "durable_archived": archived,
        })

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
        durable_receipt = None
        if self.durable_store is not None:
            durable_receipt = self.durable_store.archive_blob(primary, spec.blob_id)
        return self._track_cache_receipt({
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
            "durable_archive": durable_receipt,
        })

    def _resume_partial(
        self, spec: HuggingFaceModelFile, primary_node: str,
        replica_nodes: list[str], token_env: str = "HF_TOKEN",
        timeout: float = 120.0,
    ) -> dict | None:
        """Complete an interrupted model upload using only missing HTTP byte ranges."""
        primary = self.volume.nodes[primary_node]
        try:
            head = primary.head(spec.blob_id)
        except StorageRemoteError as exc:
            if "KeyError" in str(exc):
                return None
            raise
        if not head:
            return None
        if head.get("metadata") != spec.metadata:
            raise IntegrityError("partial model cache identity differs from requested model file")
        if head.get("complete"):
            return None
        total_size = head.get("total_size")
        expected_sha = head.get("whole_sha256")
        if (type(total_size) is not int or total_size <= 0
                or not isinstance(expected_sha, str)
                or not _SHA256_RE.fullmatch(expected_sha)):
            # A ranged reconstruction is safe only when the original upload
            # fixed both the complete size and whole-file digest.
            return None
        if spec.expected_sha256 and spec.expected_sha256 != expected_sha:
            raise IntegrityError("partial model cache digest differs from requested SHA-256")

        headers = {"User-Agent": "MatrixFlow-Model-Cache/1.0"}
        token = os.environ.get(token_env) if token_env else None
        if token:
            headers["Authorization"] = f"Bearer {token}"

        def fetch_range(start: int, end: int):
            range_headers = dict(headers)
            range_headers["Range"] = f"bytes={start}-{end}"
            request = urllib.request.Request(
                spec.resolve_url, headers=range_headers, method="GET",
            )
            try:
                return self._opener(request, timeout=timeout)
            except (urllib.error.URLError, OSError) as exc:
                raise StorageProtocolError(
                    f"Hugging Face ranged model request failed ({type(exc).__name__})"
                ) from None

        try:
            uploaded = primary.upload_missing_chunks(spec.blob_id, fetch_range)
        except RangeNotSupported:
            # Some mirrors/CDNs ignore Range. Fall back to the existing
            # sequential streaming path, which still avoids retransmitting
            # chunks already held by the worker.
            return None

        verification = uploaded["verification"]
        acknowledgements = [
            replicate_blob(primary, self.volume.nodes[node], spec.blob_id)
            for node in replica_nodes
        ]
        archived = None
        if self.durable_store is not None:
            archived = self.durable_store.archive_blob(primary, spec.blob_id)
        return self._track_cache_receipt({
            "blob_id": spec.blob_id,
            "provider": "huggingface",
            "repository": spec.repository,
            "revision": spec.revision,
            "filename": spec.filename,
            "size_bytes": verification["size_bytes"],
            "sha256": verification["sha256"],
            "primary_node": primary_node,
            "source_node": primary_node,
            "replica_nodes": replica_nodes,
            "replica_acknowledgements": acknowledgements,
            "uploaded_chunks": uploaded["uploaded_chunks"],
            "already_cached": False,
            "resumed_ranges": True,
            "durable_archive": archived,
        })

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

        resumed = self._resume_partial(
            spec, primary_node, placements[1:], token_env=token_env,
            timeout=timeout,
        )
        if resumed is not None:
            return resumed

        headers = {"User-Agent": "MatrixFlow-Model-Cache/1.0"}
        token = os.environ.get(token_env) if token_env else None
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(spec.resolve_url, headers=headers, method="GET")
        # Do not log the request, token, redirected URL or signed query parameters.
        try:
            response = self._opener(request, timeout=timeout)
        except (urllib.error.URLError, OSError) as exc:
            raise StorageProtocolError(
                f"Hugging Face model request failed ({type(exc).__name__})"
            ) from None
        with response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise StorageProtocolError(f"unexpected upstream HTTP status {status}")
            try:
                return self.cache_response(
                    spec, response, primary_node, replica_nodes, chunk_size,
                )
            except (urllib.error.URLError, OSError) as exc:
                raise StorageProtocolError(
                    f"Hugging Face model stream failed ({type(exc).__name__})"
                ) from None

    def _hub_model_info(
        self, repository: str, revision: str,
        token_env: str = "HF_TOKEN", timeout: float = 120.0,
    ) -> dict:
        """Resolve a Hub revision and enumerate its repository files."""
        parts = repository.split("/")
        if len(parts) != 2 or not all(_REPO_PART_RE.fullmatch(p) for p in parts):
            raise ValueError("repository must be a namespace/model identifier")
        if not isinstance(revision, str) or not revision or len(revision) > 160:
            raise ValueError("revision must be a safe non-empty identifier")
        headers = {"User-Agent": "MatrixFlow-Model-Cache/1.0"}
        token = os.environ.get(token_env) if token_env else None
        if token:
            headers["Authorization"] = f"Bearer {token}"
        path = "/".join(quote(part, safe="") for part in parts)
        query = urlencode({"revision": revision, "blobs": "true"})
        url = f"https://huggingface.co/api/models/{path}?{query}"
        request = urllib.request.Request(url, headers=headers, method="GET")
        # Bound metadata responses: model weights are never returned by this API.
        try:
            response = self._opener(request, timeout=timeout)
        except (urllib.error.URLError, OSError) as exc:
            raise StorageProtocolError(
                f"Hugging Face metadata request failed ({type(exc).__name__})"
            ) from None
        with response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise StorageProtocolError(f"unexpected Hugging Face metadata HTTP status {status}")
            parts = []
            received = 0
            while received <= 4 * 1024 * 1024:
                block = response.read(min(64 * 1024, 4 * 1024 * 1024 + 1 - received))
                if not block:
                    break
                parts.append(block)
                received += len(block)
            raw = b"".join(parts)
        if len(raw) > 4 * 1024 * 1024:
            raise StorageProtocolError("Hugging Face model metadata exceeds the 4 MiB limit")
        try:
            info = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StorageProtocolError("Hugging Face returned invalid model metadata") from exc
        commit = info.get("sha")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40,64}", commit):
            raise StorageProtocolError("Hugging Face metadata did not return an immutable commit SHA")
        if not isinstance(info.get("siblings"), list):
            raise StorageProtocolError("Hugging Face metadata did not contain a repository file list")
        return info

    @staticmethod
    def select_model_files(
        siblings: Iterable[dict], weight_patterns: Iterable[str] | None = None,
    ) -> list[str]:
        """Choose one complete weight format plus model/tokenizer/index metadata.

        Safetensors is preferred over PyTorch .bin when no explicit patterns are
        supplied. A GGUF repository with multiple quantizations requires an
        explicit pattern to avoid downloading every quantized variant.
        """
        records = []
        for item in siblings:
            if isinstance(item, str):
                filename = item
                record = {"rfilename": item}
            elif isinstance(item, dict):
                filename = item.get("rfilename") or item.get("path")
                record = item
            else:
                continue
            if isinstance(filename, str) and filename and not filename.startswith("/"):
                records.append((filename, record))
        if not records:
            raise StorageProtocolError("Hugging Face model repository contains no files")
        names = sorted({filename for filename, _ in records})
        weight_names = []
        for filename in names:
            base = filename.rsplit("/", 1)[-1].lower()
            if (filename.lower().endswith((".safetensors", ".gguf"))
                    or base.startswith(("pytorch_model", "model", "adapter_model"))
                    and base.endswith((".bin", ".pt", ".pth"))):
                weight_names.append(filename)
        if isinstance(weight_patterns, str):
            weight_patterns = [weight_patterns]
        patterns = list(weight_patterns or [])
        if patterns:
            if not all(isinstance(pattern, str) and pattern for pattern in patterns):
                raise ValueError("weight_patterns must contain non-empty glob strings")
            selected_weights = [
                name for name in weight_names
                if any(fnmatchcase(name, pattern) for pattern in patterns)
            ]
            if not selected_weights:
                raise StorageProtocolError("weight_patterns matched no model weight files")
        else:
            safe = [name for name in weight_names if name.lower().endswith(".safetensors")]
            pytorch = [
                name for name in weight_names
                if name.lower().endswith((".bin", ".pt", ".pth"))
            ]
            gguf = [name for name in weight_names if name.lower().endswith(".gguf")]
            if safe:
                selected_weights = safe
            elif pytorch:
                selected_weights = pytorch
            elif len(gguf) == 1:
                selected_weights = gguf
            elif len(gguf) > 1:
                raise StorageProtocolError(
                    "repository contains multiple GGUF quantizations; provide weight_patterns"
                )
            else:
                raise StorageProtocolError("no supported model weight files were found")
        metadata_names = {
            "config.json", "generation_config.json", "tokenizer.json",
            "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
            "merges.txt", "added_tokens.json", "tokenizer.model", "spiece.model",
            "sentencepiece.bpe.model", "preprocessor_config.json",
            "processor_config.json", "video_preprocessor_config.json",
            "chat_template.json",
        }
        metadata = [
            name for name in names
            if name.rsplit("/", 1)[-1] in metadata_names
            or name.lower().endswith(".index.json")
        ]
        return sorted(set(selected_weights + metadata))

    def cache_huggingface_model(
        self, repository: str, revision: str, primary_node: str,
        replica_nodes: list[str] | None = None,
        weight_patterns: Iterable[str] | None = None,
        chunk_size: int = 8 * 1024 * 1024,
        token_env: str = "HF_TOKEN", timeout: float = 120.0,
        max_total_bytes: int | None = None,
    ) -> dict:
        """Discover, pin, download and replicate a model snapshot from the Hub."""
        info = self._hub_model_info(repository, revision, token_env, timeout)
        commit = info["sha"]
        siblings = info["siblings"]
        selected = self.select_model_files(siblings, weight_patterns)
        by_name = {
            item.get("rfilename") or item.get("path"): item
            for item in siblings if isinstance(item, dict)
        }
        expected = {}
        total_known = 0
        unknown_size_files = []
        for filename in selected:
            item = by_name.get(filename, {})
            size = item.get("size")
            if type(size) is int and size >= 0:
                total_known += size
            else:
                unknown_size_files.append(filename)
            lfs = item.get("lfs")
            digest = lfs.get("sha256") if isinstance(lfs, dict) else None
            if isinstance(digest, str) and _SHA256_RE.fullmatch(digest):
                expected[filename] = digest
        if max_total_bytes is not None:
            if type(max_total_bytes) is not int or max_total_bytes <= 0:
                raise ValueError("max_total_bytes must be a positive integer")
            if unknown_size_files:
                raise StorageProtocolError(
                    "cannot enforce max_total_bytes because Hub metadata omitted sizes for: "
                    + ", ".join(unknown_size_files[:8])
                )
            if total_known > max_total_bytes:
                raise StorageProtocolError(
                    f"selected model files require {total_known} bytes, "
                    f"exceeding the {max_total_bytes}-byte cache limit"
                )
        receipt = self.cache_model_files(
            repository, commit, selected, primary_node, replica_nodes,
            chunk_size, token_env, timeout, expected,
        )
        receipt["requested_revision"] = revision
        receipt["resolved_revision"] = commit
        receipt["selected_weight_files"] = [
            name for name in selected if name not in {
                "config.json", "generation_config.json", "tokenizer.json",
                "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
                "merges.txt", "added_tokens.json", "tokenizer.model", "spiece.model",
                "sentencepiece.bpe.model", "preprocessor_config.json",
                "processor_config.json", "video_preprocessor_config.json",
                "chat_template.json",
            } and not name.lower().endswith(".index.json")
        ]
        receipt["known_total_size_bytes"] = total_known
        return receipt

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
        expected_sha256_by_filename: Mapping[str, str] | None = None,
    ) -> dict:
        """Cache selected shards/config files and publish a replicated model index."""
        placements = self._placements(primary_node, replica_nodes)
        entries = []
        expected_sha256_by_filename = expected_sha256_by_filename or {}
        for filename in filenames:
            spec = HuggingFaceModelFile(
                repository, revision, filename,
                expected_sha256=expected_sha256_by_filename.get(filename),
            )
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
        if self.durable_store is not None:
            self.durable_store.archive_blob(
                self.volume.nodes[primary_node], model_id,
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
