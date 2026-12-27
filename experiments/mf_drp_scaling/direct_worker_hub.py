#!/usr/bin/env python3
"""Authenticated direct packet receiver for MatrixFlow distributed workers."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import struct
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PACKET_HEADER = struct.Struct("<8s6I4QdQ")
PACKET_MAGIC = b"MFDRPI42"
MAX_JSON_BYTES = 1 * 1024 * 1024
MAX_COMPRESSED_BYTES = 24 * 1024 * 1024
MAX_PACKET_BYTES = 20 * 1024 * 1024


class MatrixFlowHub:
    def __init__(
        self,
        secret: str,
        target_fingerprint: str,
        root: Path,
        max_matches_per_shard: int,
        dim: int = 4096,
        shards: int = 4,
    ):
        if shards != 4 or dim < 64 or dim > 8192 or dim & (dim - 1) or dim % shards:
            raise ValueError("invalid direct hub workload dimensions")
        self.secret = secret
        self.target_fingerprint = target_fingerprint
        self.root = root
        self.max_matches_per_shard = max_matches_per_shard
        self.dim = dim
        self.shards = shards
        self.lock = threading.Lock()
        self.root.mkdir(parents=True, exist_ok=True)

    def candidate_dir(self, candidate: int) -> Path:
        return self.root / f"mf-drp-4096-acquire-{candidate}"

    def status(self) -> dict[str, Any]:
        admitted = {s: [] for s in range(self.shards)}
        packets = {s: [] for s in range(self.shards)}
        for profile_path in self.root.glob("mf-drp-4096-acquire-*/profile.json"):
            try:
                p = json.loads(profile_path.read_text())
                c = int(p["candidate_id"])
                s = c % self.shards
                admitted[s].append(c)
                packet = profile_path.parent / f"worker-{s}.bin"
                if packet.is_file():
                    packets[s].append(c)
            except Exception:
                continue
        return {
            "status": "ready",
            "target_fingerprint": self.target_fingerprint,
            "dimension": self.dim,
            "shards": self.shards,
            "max_matches_per_shard": self.max_matches_per_shard,
            "registered_per_shard": {str(k): len(v) for k, v in admitted.items()},
            "packets_per_shard": {str(k): len(v) for k, v in packets.items()},
            "candidate_ids_per_shard": {str(k): sorted(v) for k, v in admitted.items()},
            "packet_candidate_ids_per_shard": {str(k): sorted(v) for k, v in packets.items()},
            "unix_time": time.time(),
        }

    def register(self, profile: dict[str, Any]) -> tuple[bool, str, int]:
        candidate = int(profile.get("candidate_id", -1))
        shard = candidate % self.shards if candidate >= 0 else -1
        if candidate < 0 or shard < 0 or not profile.get("accepted"):
            return False, "profile_not_accepted", shard
        if profile.get("phase") != "acquire":
            return False, "wrong_profile_phase", shard
        if profile.get("fingerprint") != self.target_fingerprint:
            return False, "fingerprint_mismatch", shard
        if int(profile.get("shard", -1)) != shard:
            return False, "shard_assignment_mismatch", shard
        sig = profile.get("signature", {})
        if sig.get("avx2") is not True:
            return False, "avx2_required", shard

        with self.lock:
            candidate_dir = self.candidate_dir(candidate)
            profile_path = candidate_dir / "profile.json"
            if profile_path.exists():
                return True, "already_registered", shard
            current = []
            for p in self.root.glob("mf-drp-4096-acquire-*/profile.json"):
                try:
                    item = json.loads(p.read_text())
                    if int(item.get("candidate_id", -1)) % self.shards == shard:
                        current.append(int(item["candidate_id"]))
                except Exception:
                    pass
            if len(current) >= self.max_matches_per_shard:
                return False, "shard_admission_limit_reached", shard
            candidate_dir.mkdir(parents=True, exist_ok=True)
            self._atomic_write(profile_path, json.dumps(profile, sort_keys=True).encode())
            return True, "admitted", shard

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=".mf-upload-", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_name, path)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    def store_packet(self, candidate: int, compressed: bytes, claimed_sha: str) -> dict[str, Any]:
        actual_sha = hashlib.sha256(compressed).hexdigest()
        if not claimed_sha or actual_sha.lower() != claimed_sha.lower():
            raise ValueError("compressed payload SHA-256 mismatch")
        raw = gzip.decompress(compressed)
        if len(raw) > MAX_PACKET_BYTES or len(raw) < PACKET_HEADER.size:
            raise ValueError("decompressed packet size out of bounds")
        (magic, version, dim, shard, shards, first, rows,
         passes, elapsed_ns, start_ns, finish_ns, baseline_ms,
         checksum) = PACKET_HEADER.unpack_from(raw)
        expected_size = PACKET_HEADER.size + rows * dim * 4
        if magic != PACKET_MAGIC or version != 2:
            raise ValueError("binary packet magic/version mismatch")
        if len(raw) != expected_size or len(raw) > MAX_PACKET_BYTES:
            raise ValueError("binary packet length mismatch")
        if dim != self.dim or shards != self.shards or shard != candidate % self.shards:
            raise ValueError("binary packet shape/shard mismatch")
        if rows != self.dim // self.shards or first != shard * rows:
            raise ValueError("binary packet row range mismatch")
        if passes <= 0 or elapsed_ns <= 0 or finish_ns <= start_ns or baseline_ms <= 0:
            raise ValueError("binary packet timing metadata invalid")

        with self.lock:
            cdir = self.candidate_dir(candidate)
            profile_path = cdir / "profile.json"
            if not profile_path.is_file():
                raise ValueError("candidate was not admitted")
            profile = json.loads(profile_path.read_text())
            if profile.get("fingerprint") != self.target_fingerprint:
                raise ValueError("candidate registration fingerprint changed")
            packet_path = cdir / f"worker-{shard}.bin"
            if packet_path.exists():
                raise ValueError("candidate already submitted a packet")
            self._atomic_write(packet_path, raw)
            receipt = {
                "candidate_id": candidate,
                "shard": shard,
                "compressed_bytes": len(compressed),
                "packet_bytes": len(raw),
                "compressed_sha256": actual_sha,
                "packet_checksum": checksum,
                "received_unix_time": time.time(),
            }
            self._atomic_write(
                cdir / "receipt.json",
                json.dumps(receipt, sort_keys=True).encode(),
            )
        return receipt

    def release(self, candidate: int) -> bool:
        with self.lock:
            cdir = self.candidate_dir(candidate)
            if not (cdir / "profile.json").exists():
                return False
            if (cdir / "worker-" + str(candidate % self.shards) + ".bin").exists():
                return False
            import shutil
            shutil.rmtree(cdir, ignore_errors=True)
            return True


def handler_for(hub: MatrixFlowHub):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MatrixFlowWorkerHub/1.0"

        def _authorized(self) -> bool:
            return self.headers.get("Authorization", "") == f"Bearer {hub.secret}"

        def _send(self, status: int, payload: dict[str, Any]):
            body = json.dumps(payload, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read(self, limit: int) -> bytes:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise ValueError("invalid_content_length")
            if length <= 0 or length > limit:
                raise OverflowError("payload_size_out_of_bounds")
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("truncated_request_body")
            return body

        def do_GET(self):
            if not self._authorized():
                self._send(403, {"error": "forbidden"})
                return
            if self.path == "/health":
                self._send(200, hub.status())
                return
            if self.path == "/status":
                self._send(200, hub.status())
                return
            self._send(404, {"error": "not_found"})

        def do_POST(self):
            if not self._authorized():
                self._send(403, {"error": "forbidden"})
                return
            if self.path == "/register":
                try:
                    body = self._read(MAX_JSON_BYTES)
                    profile = json.loads(body)
                    accepted, reason, shard = hub.register(profile)
                    status = 200 if accepted else 409
                    self._send(status, {
                        "accepted": accepted,
                        "reason": reason,
                        "candidate_id": profile.get("candidate_id"),
                        "shard": shard,
                    })
                except OverflowError as exc:
                    self._send(413, {"error": str(exc)})
                except Exception as exc:
                    self._send(400, {"error": str(exc)})
                return

            match = re.fullmatch(r"/submit/([0-9]+)", self.path)
            if match:
                candidate = int(match.group(1))
                if self.headers.get("Content-Encoding", "").lower() != "gzip":
                    self._send(415, {"error": "gzip_required"})
                    return
                try:
                    compressed = self._read(MAX_COMPRESSED_BYTES)
                    receipt = hub.store_packet(
                        candidate,
                        compressed,
                        self.headers.get("X-Payload-SHA256", ""),
                    )
                    self._send(200, {"status": "stored", **receipt})
                except OverflowError as exc:
                    self._send(413, {"error": str(exc)})
                except Exception as exc:
                    self._send(400, {"error": str(exc)})
                return

            release_match = re.fullmatch(r"/release/([0-9]+)", self.path)
            if release_match:
                released = hub.release(int(release_match.group(1)))
                self._send(200, {"released": released})
                return
            self._send(404, {"error": "not_found"})

        def log_message(self, fmt, *args):
            print("MF_DRP_HUB_HTTP " + (fmt % args), flush=True)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--secret", required=True)
    parser.add_argument("--target-fingerprint", required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-matches-per-shard", type=int, default=5)
    parser.add_argument("--dimension", type=int, default=4096)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{64}", args.target_fingerprint):
        parser.error("target fingerprint must be 64 lowercase hexadecimal characters")
    hub = MatrixFlowHub(
        args.secret,
        args.target_fingerprint,
        Path(args.directory),
        args.max_matches_per_shard,
        dim=args.dimension,
    )
    server = ThreadingHTTPServer(("0.0.0.0", args.port), handler_for(hub))
    server.daemon_threads = True
    print(
        f"MF_DRP_LIVE_HUB_READY port={args.port} dim={hub.dim} "
        f"max_matches_per_shard={hub.max_matches_per_shard}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
