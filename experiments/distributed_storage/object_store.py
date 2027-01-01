#!/usr/bin/env python3
"""Durable S3-compatible archive for MatrixFlow content-addressed model blobs.

The controller streams chunks from a live storage worker into the object store;
workers never receive object-store credentials. Cloudflare R2 and AWS S3 are
supported through the same boto3-compatible client interface.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Mapping

from storage_service import IntegrityError, StorageProtocolError, StorageClient

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_BLOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
MAX_CHUNK_BYTES = 16 * 1024 * 1024
MANIFEST_SCHEMA = "matrixflow-object-archive-v1"


class ObjectArchiveError(RuntimeError):
    """A durable archive object is missing, malformed or inconsistent."""


class S3CompatibleObjectStore:
    """Content-addressed, durable object tier with immutable manifests.

    boto3 is optional and is imported only by from_environment(). Tests and
    alternate S3 implementations may inject any client with the standard
    head_object, put_object and get_object methods.
    """

    def __init__(self, client, bucket: str, prefix: str = "matrixflow"):
        if client is None:
            raise ValueError("an S3-compatible client is required")
        if not isinstance(bucket, str) or not bucket or len(bucket) > 255:
            raise ValueError("bucket must be a non-empty name")
        prefix = prefix.strip("/")
        if (not prefix or len(prefix) > 200
                or any(part in {"", ".", ".."} for part in prefix.split("/"))):
            raise ValueError("prefix must be a safe relative object-key prefix")
        self.client = client
        self.bucket = bucket
        self.prefix = prefix

    @classmethod
    def from_environment(
        cls, prefix: str = "matrixflow", environ: Mapping[str, str] | None = None,
    ) -> "S3CompatibleObjectStore":
        env = os.environ if environ is None else environ
        endpoint = env.get("MATRIXFLOW_OBJECT_STORE_ENDPOINT")
        bucket = env.get("MATRIXFLOW_OBJECT_STORE_BUCKET")
        access_key = env.get("MATRIXFLOW_OBJECT_STORE_ACCESS_KEY_ID")
        secret_key = env.get("MATRIXFLOW_OBJECT_STORE_SECRET_ACCESS_KEY")
        if not all((endpoint, bucket, access_key, secret_key)):
            raise ValueError(
                "object archive requires endpoint, bucket, access key ID and secret key"
            )
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError(
                "boto3 is required for the optional S3-compatible object archive"
            ) from exc
        kwargs = {
            "service_name": "s3",
            "endpoint_url": endpoint,
            "aws_access_key_id": access_key,
            "aws_secret_access_key": secret_key,
            "region_name": env.get("MATRIXFLOW_OBJECT_STORE_REGION", "auto"),
        }
        session_token = env.get("MATRIXFLOW_OBJECT_STORE_SESSION_TOKEN")
        if session_token:
            kwargs["aws_session_token"] = session_token
        client = boto3.client(**kwargs)
        return cls(client, bucket, prefix)

    def _chunk_key(self, digest: str) -> str:
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ValueError("invalid SHA-256 content key")
        return f"{self.prefix}/chunks/{digest[:2]}/{digest}"

    def _manifest_key(self, blob_id: str) -> str:
        if not isinstance(blob_id, str) or not _BLOB_ID.fullmatch(blob_id):
            raise ValueError("invalid blob identifier")
        return f"{self.prefix}/blobs/{blob_id}.json"

    @staticmethod
    def _missing(exc: Exception) -> bool:
        response = getattr(exc, "response", None)
        error = response.get("Error", {}) if isinstance(response, dict) else {}
        code = str(error.get("Code", ""))
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode") if isinstance(response, dict) else None
        return code in {"404", "NoSuchKey", "NotFound", "NoSuchBucket"} or status == 404

    def _head(self, key: str):
        try:
            return self.client.head_object(Bucket=self.bucket, Key=key)
        except Exception as exc:
            if self._missing(exc):
                return None
            raise

    def has_blob(self, blob_id: str) -> bool:
        return self._head(self._manifest_key(blob_id)) is not None

    def put_chunk(self, digest: str, data: bytes) -> dict:
        key = self._chunk_key(digest)
        if not isinstance(data, bytes) or not 0 < len(data) <= MAX_CHUNK_BYTES:
            raise ValueError("archive chunks must be 1..16 MiB")
        actual = hashlib.sha256(data).hexdigest()
        if actual != digest:
            raise IntegrityError("archive chunk digest does not match its content key")
        head = self._head(key)
        if head is not None:
            metadata = head.get("Metadata") or {}
            if (head.get("ContentLength") != len(data)
                    or metadata.get("sha256") != digest):
                raise IntegrityError("existing durable chunk has conflicting metadata")
            return {"key": key, "sha256": digest, "size_bytes": len(data), "already_present": True}
        self.client.put_object(
            Bucket=self.bucket, Key=key, Body=data,
            ContentType="application/octet-stream",
            Metadata={"sha256": digest},
        )
        check = self._head(key)
        if (check is None or check.get("ContentLength") != len(data)
                or (check.get("Metadata") or {}).get("sha256") != digest):
            raise ObjectArchiveError("object store did not confirm the uploaded chunk")
        return {"key": key, "sha256": digest, "size_bytes": len(data), "already_present": False}

    def get_chunk(self, digest: str, expected_size: int) -> bytes:
        if type(expected_size) is not int or not 0 < expected_size <= MAX_CHUNK_BYTES:
            raise ValueError("invalid durable chunk size")
        key = self._chunk_key(digest)
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except Exception as exc:
            if self._missing(exc):
                raise KeyError(digest) from exc
            raise
        body = response.get("Body")
        if body is None:
            raise ObjectArchiveError("object store returned no chunk body")
        try:
            parts = []
            remaining = expected_size + 1
            while remaining:
                part = body.read(min(64 * 1024, remaining))
                if not part:
                    break
                parts.append(part)
                remaining -= len(part)
            data = b"".join(parts)
        finally:
            close = getattr(body, "close", None)
            if callable(close):
                close()
        if len(data) != expected_size or hashlib.sha256(data).hexdigest() != digest:
            raise IntegrityError("durable chunk failed size or SHA-256 verification")
        return data

    @staticmethod
    def _validate_manifest(manifest: dict) -> dict:
        if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
            raise ObjectArchiveError("unsupported durable archive manifest")
        blob_id = manifest.get("blob_id")
        if not isinstance(blob_id, str) or not _BLOB_ID.fullmatch(blob_id):
            raise ObjectArchiveError("durable manifest has an invalid blob ID")
        size = manifest.get("total_size")
        chunk_size = manifest.get("chunk_size")
        chunks = manifest.get("chunks")
        total_chunks = manifest.get("total_chunks")
        whole = manifest.get("whole_sha256")
        if (type(size) is not int or size <= 0
                or type(chunk_size) is not int or not 1 <= chunk_size <= MAX_CHUNK_BYTES
                or type(total_chunks) is not int
                or total_chunks != (size + chunk_size - 1) // chunk_size
                or not isinstance(chunks, list) or len(chunks) != total_chunks
                or not isinstance(whole, str) or not _SHA256.fullmatch(whole)):
            raise ObjectArchiveError("durable manifest dimensions are invalid")
        running_size = 0
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict) or chunk.get("index") != index:
                raise ObjectArchiveError("durable manifest chunk sequence is invalid")
            digest = chunk.get("sha256")
            chunk_bytes = chunk.get("size_bytes")
            expected = min(chunk_size, size - index * chunk_size)
            if (not isinstance(digest, str) or not _SHA256.fullmatch(digest)
                    or type(chunk_bytes) is not int or chunk_bytes != expected):
                raise ObjectArchiveError("durable manifest chunk record is invalid")
            running_size += chunk_bytes
        if running_size != size:
            raise ObjectArchiveError("durable manifest chunk sizes do not sum to blob size")
        return manifest

    def put_manifest(self, manifest: dict) -> dict:
        manifest = self._validate_manifest(manifest)
        encoded = json.dumps(
            manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        ).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        key = self._manifest_key(manifest["blob_id"])
        head = self._head(key)
        if head is not None:
            existing = self.get_manifest(manifest["blob_id"])
            if existing != manifest:
                raise IntegrityError("durable blob ID already has a different manifest")
            return {"key": key, "sha256": digest, "already_present": True}
        self.client.put_object(
            Bucket=self.bucket, Key=key, Body=encoded,
            ContentType="application/json",
            Metadata={"sha256": digest, "blob_id": manifest["blob_id"]},
        )
        check = self._head(key)
        if (check is None or check.get("ContentLength") != len(encoded)
                or (check.get("Metadata") or {}).get("sha256") != digest):
            raise ObjectArchiveError("object store did not confirm the blob manifest")
        return {"key": key, "sha256": digest, "already_present": False}

    def get_manifest(self, blob_id: str) -> dict:
        key = self._manifest_key(blob_id)
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except Exception as exc:
            if self._missing(exc):
                raise KeyError(blob_id) from exc
            raise
        body = response.get("Body")
        if body is None:
            raise ObjectArchiveError("object store returned no manifest body")
        try:
            parts = []
            received = 0
            while received <= 8 * 1024 * 1024:
                part = body.read(min(64 * 1024, 8 * 1024 * 1024 + 1 - received))
                if not part:
                    break
                parts.append(part)
                received += len(part)
            encoded = b"".join(parts)
        finally:
            close = getattr(body, "close", None)
            if callable(close):
                close()
        if len(encoded) > 8 * 1024 * 1024:
            raise ObjectArchiveError("durable manifest exceeds 8 MiB")
        head = self._head(key)
        expected_digest = (head.get("Metadata") or {}).get("sha256") if head else None
        if not expected_digest or hashlib.sha256(encoded).hexdigest() != expected_digest:
            raise IntegrityError("durable manifest object failed its metadata digest")
        try:
            manifest = json.loads(encoded)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ObjectArchiveError("durable manifest is not valid JSON") from exc
        manifest = self._validate_manifest(manifest)
        if manifest["blob_id"] != blob_id:
            raise ObjectArchiveError("durable manifest blob identity mismatch")
        return manifest

    def archive_blob(self, source: StorageClient, blob_id: str) -> dict:
        """Commit every verified chunk, then publish the manifest last."""
        manifest = source.manifest(blob_id)
        if not manifest.get("complete"):
            raise ObjectArchiveError("only completed swarm blobs can be archived")
        source_verification = source.verify(blob_id)
        if (not source_verification.get("verified")
                or source_verification.get("sha256") != manifest.get("whole_sha256")):
            raise IntegrityError("source worker did not verify the complete blob")
        seen = 0

        def save_chunk(info: dict, data: bytes) -> None:
            nonlocal seen
            index = info.get("index")
            if type(index) is not int or not 0 <= index < len(manifest["chunks"]):
                raise ObjectArchiveError("source stream returned an invalid chunk index")
            expected = manifest["chunks"][index]
            if (expected.get("sha256") != info.get("sha256")
                    or expected.get("size_bytes") != len(data)):
                raise IntegrityError(f"source stream chunk {index} differs from its manifest")
            self.put_chunk(info["sha256"], data)
            seen += 1

        exported = source.export_blob(blob_id, save_chunk)
        if (seen != manifest["total_chunks"]
                or exported.get("whole_sha256") != manifest["whole_sha256"]):
            raise IntegrityError("durable archive did not receive every verified source chunk")
        archive_manifest = {
            "schema": MANIFEST_SCHEMA,
            "blob_id": blob_id,
            "complete": True,
            "filename": manifest["filename"],
            "total_size": manifest["total_size"],
            "chunk_size": manifest["chunk_size"],
            "total_chunks": manifest["total_chunks"],
            "whole_sha256": manifest["whole_sha256"],
            "metadata": manifest["metadata"],
            "chunks": manifest["chunks"],
        }
        manifest_receipt = self.put_manifest(archive_manifest)
        return {
            "blob_id": blob_id, "sha256": manifest["whole_sha256"],
            "size_bytes": manifest["total_size"], "chunks": seen,
            "durable": True, "manifest_key": manifest_receipt["key"],
        }

    def restore_blob(self, target: StorageClient, blob_id: str) -> dict:
        """Restore a complete model blob onto a newly joined storage worker."""
        manifest = self.get_manifest(blob_id)
        result = target.import_blob(
            manifest,
            lambda chunk: self.get_chunk(chunk["sha256"], chunk["size_bytes"]),
        )
        if (not result.get("verified")
                or result.get("sha256") != manifest["whole_sha256"]):
            raise IntegrityError("restored worker blob does not match the durable archive")
        return {
            "blob_id": blob_id, "node_id": target.node_id,
            "sha256": result["sha256"], "size_bytes": result["size_bytes"],
            "verified": True, "durable_restore": True,
        }
