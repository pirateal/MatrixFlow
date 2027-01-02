#!/usr/bin/env python3
"""Persistent, CPU-only warm model/runtime slots for MatrixFlow HyperCloud.

Model artifacts are immutable and SHA-256 verified before a runtime can use them.
Runtime processes are launched without a shell and are restricted to llama-server
with GPU offload explicitly disabled. Bind only to loopback or a private overlay IP.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import platform
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

_EXPERIMENTS = str(Path(__file__).resolve().parents[1])
if _EXPERIMENTS not in sys.path:
    sys.path.insert(0, _EXPERIMENTS)

from hypercloud.ai_inference.model_manifest import ManifestError, validate_manifest

_SLOT = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class WarmLabError(RuntimeError):
    """Invalid warm-lab operation or runtime lifecycle failure."""


class WarmModelCache:
    """Immutable per-worker model cache intended for a persistent host volume."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _model_path(self, digest: str) -> Path:
        if not isinstance(digest, str) or not _SHA.fullmatch(digest):
            raise WarmLabError("invalid model SHA-256")
        return self.root / digest[:2] / (digest + ".gguf")

    @staticmethod
    def _hash_file(path: Path) -> tuple[int, str]:
        digest = hashlib.sha256()
        total = 0
        with path.open("rb") as stream:
            while True:
                block = stream.read(4 * 1024 * 1024)
                if not block:
                    break
                total += len(block)
                digest.update(block)
        return total, digest.hexdigest()

    def install(self, source: str | Path, raw_manifest: dict[str, Any]) -> dict[str, Any]:
        """Copy a pre-fetched model into the content-addressed cache and verify it."""
        manifest = validate_manifest(raw_manifest)
        source_path = Path(source).expanduser().resolve(strict=True)
        if not source_path.is_file():
            raise WarmLabError("model source must be a regular file")
        destination = self._model_path(manifest["sha256"])
        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.exists():
            size, digest = self._hash_file(destination)
            if size != manifest["size_bytes"] or digest != manifest["sha256"]:
                raise WarmLabError("existing cached model failed integrity verification")
            return self._record(destination, manifest, cache_hit=True)

        temporary = destination.with_name("." + destination.name + ".partial")
        hasher = hashlib.sha256()
        total = 0
        try:
            with source_path.open("rb") as incoming, temporary.open("xb") as outgoing:
                while True:
                    block = incoming.read(4 * 1024 * 1024)
                    if not block:
                        break
                    total += len(block)
                    if total > manifest["size_bytes"]:
                        raise WarmLabError("model source exceeds declared size")
                    hasher.update(block)
                    outgoing.write(block)
                outgoing.flush()
                os.fsync(outgoing.fileno())
            if total != manifest["size_bytes"]:
                raise WarmLabError("model source size does not match manifest")
            if hasher.hexdigest() != manifest["sha256"]:
                raise WarmLabError("model source SHA-256 does not match manifest")
            os.replace(temporary, destination)
            try:
                destination.chmod(0o444)
            except OSError:
                pass
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
        return self._record(destination, manifest, cache_hit=False)

    def resolve(self, raw_manifest: dict[str, Any]) -> Path:
        manifest = validate_manifest(raw_manifest)
        path = self._model_path(manifest["sha256"])
        if not path.is_file():
            raise WarmLabError("model is not cached on this worker")
        size, digest = self._hash_file(path)
        if size != manifest["size_bytes"] or digest != manifest["sha256"]:
            raise WarmLabError("cached model failed integrity verification")
        return path

    def _record(self, path: Path, manifest: dict[str, Any], *, cache_hit: bool) -> dict[str, Any]:
        record = {
            "model_id": manifest["model_id"],
            "revision": manifest["revision"],
            "sha256": manifest["sha256"],
            "size_bytes": manifest["size_bytes"],
            "path": str(path),
            "cache_hit": cache_hit,
            "verified": True,
        }
        sidecar = path.with_suffix(".manifest.json")
        temp = sidecar.with_suffix(".tmp")
        temp.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        os.replace(temp, sidecar)
        return record

    def inventory(self) -> list[dict[str, Any]]:
        result = []
        for sidecar in sorted(self.root.glob("*/*.manifest.json")):
            try:
                manifest = validate_manifest(json.loads(sidecar.read_text()))
                model_path = self._model_path(manifest["sha256"])
                size, digest = self._hash_file(model_path)
                result.append({
                    "model_id": manifest["model_id"],
                    "sha256": digest,
                    "size_bytes": size,
                    "verified": size == manifest["size_bytes"] and digest == manifest["sha256"],
                    "path": str(model_path),
                })
            except (OSError, ValueError, json.JSONDecodeError, ManifestError, WarmLabError):
                result.append({"path": str(sidecar), "verified": False})
        return result


class WarmRuntimeManager:
    """Keeps named llama.cpp CPU servers alive across experiment changes."""

    def __init__(
        self,
        database: str | Path,
        cache: WarmModelCache,
        log_root: str | Path,
        *,
        readiness_timeout: float = 45.0,
    ):
        self.database = Path(database).expanduser().resolve()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.cache = cache
        self.log_root = Path(log_root).expanduser().resolve()
        self.log_root.mkdir(parents=True, exist_ok=True)
        if not 1 <= readiness_timeout <= 300:
            raise ValueError("readiness_timeout must be in range 1..300")
        self.readiness_timeout = readiness_timeout
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS warm_runtimes (
                slot TEXT PRIMARY KEY, model_id TEXT NOT NULL, model_sha256 TEXT NOT NULL,
                pid INTEGER NOT NULL, host TEXT NOT NULL, port INTEGER NOT NULL,
                threads INTEGER NOT NULL, context_length INTEGER NOT NULL,
                argv_json TEXT NOT NULL, state TEXT NOT NULL,
                created_at REAL NOT NULL, updated_at REAL NOT NULL
            )""")

    def _db(self):
        db = sqlite3.connect(self.database, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        return db

    @staticmethod
    def _validate_host(host: str) -> str:
        try:
            address = ipaddress.ip_address(host)
        except ValueError as exc:
            if host.lower() == "localhost":
                return "127.0.0.1"
            raise WarmLabError("runtime host must be a literal loopback/private IP") from exc
        if address.is_unspecified or address.is_multicast or address.is_reserved:
            raise WarmLabError("runtime must not bind to wildcard, multicast or reserved addresses")
        if not (address.is_loopback or address.is_private or address.is_link_local):
            raise WarmLabError("runtime may bind only to loopback or a private overlay address")
        return str(address)

    @staticmethod
    def _pid_argv(pid: int) -> list[str] | None:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            if stat.rsplit(")", 1)[1].strip().split()[0] == "Z":
                return None
            return [part.decode(errors="replace") for part in
                    Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if part]
        except (OSError, IndexError, ValueError):
            return None

    def _matches(self, row: sqlite3.Row) -> bool:
        argv = self._pid_argv(int(row["pid"]))
        if not argv:
            return False
        return (
            any(Path(part).name == "llama-server" for part in argv[:2])
            and "--model" in argv and str(self.cache._model_path(row["model_sha256"])) in argv
            and "--port" in argv and str(row["port"]) in argv
            and "--n-gpu-layers" in argv and "0" in argv
        )

    def _update(self, slot: str, state: str) -> None:
        with self._db() as db:
            db.execute("UPDATE warm_runtimes SET state=?,updated_at=? WHERE slot=?",
                       (state, time.time(), slot))

    def start(
        self, slot: str, raw_manifest: dict[str, Any], executable: str | Path,
        *, port: int, threads: int, context_length: int, host: str = "127.0.0.1",
    ) -> dict[str, Any]:
        if not isinstance(slot, str) or not _SLOT.fullmatch(slot):
            raise WarmLabError("invalid runtime slot")
        if type(port) is not int or not 1024 <= port <= 65535:
            raise WarmLabError("port must be in range 1024..65535")
        if type(threads) is not int or not 1 <= threads <= 256:
            raise WarmLabError("threads must be in range 1..256")
        if type(context_length) is not int or not 128 <= context_length <= 1_048_576:
            raise WarmLabError("context_length must be in range 128..1048576")
        host = self._validate_host(host)
        binary = Path(executable).expanduser().resolve(strict=True)
        if binary.name != "llama-server" or not binary.is_file() or not os.access(binary, os.X_OK):
            raise WarmLabError("executable must be an executable named llama-server")
        manifest = validate_manifest(raw_manifest)
        if manifest["runtime"] != "llama.cpp" or manifest["model_format"] != "gguf":
            raise WarmLabError("this warm runtime adapter supports llama.cpp GGUF models only")
        machine = platform.machine().lower()
        local_arch = "aarch64" if machine in {"aarch64", "arm64"} else "x86_64" if machine in {"x86_64", "amd64"} else None
        if local_arch is None or local_arch not in manifest["architectures"]:
            raise WarmLabError("model manifest does not support this worker architecture")
        if context_length > manifest["context_length"]:
            raise WarmLabError("requested context exceeds model manifest limit")
        model_path = self.cache.resolve(manifest)

        existing = self.status(slot)
        if existing and existing["running"]:
            raise WarmLabError("runtime slot is already running; stop it before replacement")
        if existing:
            self._update(slot, "stopped")

        with socket.socket() as probe:
            try:
                probe.bind((host, port))
            except OSError as exc:
                raise WarmLabError("runtime bind address or port is unavailable") from exc

        argv = [
            str(binary), "--model", str(model_path), "--host", host, "--port", str(port),
            "--threads", str(threads), "--ctx-size", str(context_length),
            "--n-gpu-layers", "0",
        ]
        log_path = self.log_root / (slot + ".log")
        log_handle = log_path.open("ab", buffering=0)
        try:
            child = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=log_handle,
                stderr=subprocess.STDOUT, close_fds=True, start_new_session=True,
            )
        finally:
            log_handle.close()

        now = time.time()
        with self._db() as db:
            db.execute("""INSERT INTO warm_runtimes VALUES(?,?,?,?,?,?,?,?,?,'starting',?,?)
                ON CONFLICT(slot) DO UPDATE SET model_id=excluded.model_id,
                model_sha256=excluded.model_sha256,pid=excluded.pid,host=excluded.host,
                port=excluded.port,threads=excluded.threads,context_length=excluded.context_length,
                argv_json=excluded.argv_json,state='starting',created_at=excluded.created_at,
                updated_at=excluded.updated_at""",
                (slot, manifest["model_id"], manifest["sha256"], child.pid, host, port,
                 threads, context_length, json.dumps(argv), now, now))

        deadline = time.monotonic() + self.readiness_timeout
        healthy = False
        while time.monotonic() < deadline:
            if child.poll() is not None:
                break
            try:
                with urlopen(f"http://{host}:{port}/health", timeout=1) as response:
                    if response.status == 200:
                        healthy = True
                        break
            except (OSError, URLError, TimeoutError):
                time.sleep(0.25)
        if not healthy:
            try:
                os.kill(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=3)
            self._update(slot, "failed")
            raise WarmLabError("llama-server did not become healthy; see slot log")
        self._update(slot, "ready")
        return self.status(slot) or {}

    def status(self, slot: str | None = None) -> dict[str, Any] | None:
        with self._db() as db:
            if slot is None:
                rows = db.execute("SELECT * FROM warm_runtimes ORDER BY slot").fetchall()
            else:
                row = db.execute("SELECT * FROM warm_runtimes WHERE slot=?", (slot,)).fetchone()
                rows = [] if row is None else [row]
        result = []
        for row in rows:
            running = self._matches(row)
            state = row["state"] if running else ("stopped" if row["state"] not in {"failed"} else "failed")
            if state != row["state"]:
                self._update(row["slot"], state)
            result.append({
                "slot": row["slot"], "model_id": row["model_id"],
                "model_sha256": row["model_sha256"], "pid": row["pid"],
                "host": row["host"], "port": row["port"], "threads": row["threads"],
                "context_length": row["context_length"], "state": state,
                "running": running, "log_path": str(self.log_root / (row["slot"] + ".log")),
            })
        if slot is not None:
            return result[0] if result else None
        return {"runtimes": result, "models": self.cache.inventory()}

    def stop(self, slot: str) -> dict[str, Any]:
        current = self.status(slot)
        if current is None:
            raise KeyError(slot)
        if not current["running"]:
            self._update(slot, "stopped")
            return self.status(slot) or {}
        pid = int(current["pid"])
        row = None
        with self._db() as db:
            row = db.execute("SELECT * FROM warm_runtimes WHERE slot=?", (slot,)).fetchone()
        if row is None or not self._matches(row):
            raise WarmLabError("refusing to signal a process that does not match the recorded runtime")
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and self._pid_argv(pid):
            time.sleep(0.05)
        if self._pid_argv(pid):
            os.kill(pid, signal.SIGKILL)
        self._update(slot, "stopped")
        return self.status(slot) or {}


def _read_manifest(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.environ.get(
        "MATRIXFLOW_WARM_LAB_ROOT", "/var/lib/matrixflow/warm-lab"))
    parser.add_argument("--db", default=None)
    parser.add_argument("--logs", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    install = sub.add_parser("cache-install")
    install.add_argument("--manifest", required=True)
    install.add_argument("--source", required=True)

    status = sub.add_parser("status")
    status.add_argument("--slot")

    start = sub.add_parser("start")
    start.add_argument("--slot", required=True)
    start.add_argument("--manifest", required=True)
    start.add_argument("--source", required=True, help="local llama-server executable")
    start.add_argument("--port", type=int, required=True)
    start.add_argument("--threads", type=int, required=True)
    start.add_argument("--context", type=int, required=True)
    start.add_argument("--host", default="127.0.0.1")

    stop = sub.add_parser("stop")
    stop.add_argument("--slot", required=True)

    args = parser.parse_args(argv)
    root = Path(args.root)
    cache = WarmModelCache(root / "models")
    manager = WarmRuntimeManager(
        args.db or root / "warm-lab.sqlite3", cache,
        args.logs or root / "logs",
    )
    try:
        if args.command == "cache-install":
            print(json.dumps(cache.install(args.source, _read_manifest(args.manifest)), indent=2))
        elif args.command == "status":
            value = manager.status(args.slot)
            print(json.dumps(value, indent=2))
        elif args.command == "start":
            value = manager.start(
                args.slot, _read_manifest(args.manifest), args.source,
                port=args.port, threads=args.threads,
                context_length=args.context, host=args.host,
            )
            print(json.dumps(value, indent=2))
        elif args.command == "stop":
            print(json.dumps(manager.stop(args.slot), indent=2))
        return 0
    except (WarmLabError, ManifestError, OSError, ValueError, KeyError) as exc:
        print(f"warm-lab: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
