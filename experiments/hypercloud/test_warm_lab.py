from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import textwrap
import unittest
from pathlib import Path

from hypercloud.warm_lab import WarmLabError, WarmModelCache, WarmRuntimeManager


def manifest_for(data: bytes) -> dict:
    architecture = "aarch64" if platform.machine().lower() in {"aarch64", "arm64"} else "x86_64"
    return {
        "schema_version": 1,
        "model_id": "tests/tiny-model",
        "source_repo": "tests/tiny-model",
        "revision": "1" * 40,
        "model_format": "gguf",
        "quantization": "Q4_K_M",
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "runtime": "llama.cpp",
        "runtime_version": "test-build",
        "tokenizer": "test-tokenizer",
        "chat_template_sha256": "2" * 64,
        "context_length": 2048,
        "memory_bytes": 1024 * 1024,
        "architectures": [architecture],
        "license": "test-only",
        "runtime_features": [],
    }


FAKE_SERVER = textwrap.dedent("""\
    #!/usr/bin/env python3
    import argparse
    from http.server import BaseHTTPRequestHandler, HTTPServer

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--threads", required=True, type=int)
    parser.add_argument("--ctx-size", required=True, type=int)
    parser.add_argument("--n-gpu-layers", required=True, type=int)
    args = parser.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
        def log_message(self, *args):
            pass

    HTTPServer((args.host, args.port), Handler).serve_forever()
""")


class WarmModelCacheTests(unittest.TestCase):
    def test_install_is_content_addressed_and_second_install_is_cache_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"model-weights-for-cache-test"
            source = root / "source.gguf"
            source.write_bytes(data)
            manifest = manifest_for(data)
            cache = WarmModelCache(root / "cache")

            first = cache.install(source, manifest)
            second = cache.install(source, manifest)

            self.assertTrue(first["verified"])
            self.assertFalse(first["cache_hit"])
            self.assertTrue(second["cache_hit"])
            self.assertEqual(cache.resolve(manifest).read_bytes(), data)
            self.assertTrue(cache.inventory()[0]["verified"])

    def test_rejects_wrong_digest_without_installing_partial_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.gguf"
            source.write_bytes(b"not-the-declared-model")
            manifest = manifest_for(b"expected-model")
            cache = WarmModelCache(root / "cache")

            with self.assertRaises(WarmLabError):
                cache.install(source, manifest)
            self.assertEqual(list((root / "cache").rglob("*.partial")), [])
            self.assertEqual(list((root / "cache").rglob("*.gguf")), [])

    def test_rechecks_existing_cache_before_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.gguf"
            source.write_bytes(b"verified-model")
            manifest = manifest_for(b"verified-model")
            cache = WarmModelCache(root / "cache")
            installed = cache.install(source, manifest)
            Path(installed["path"]).chmod(0o644)
            Path(installed["path"]).write_bytes(b"tampered-model")

            with self.assertRaises(WarmLabError):
                cache.install(source, manifest)


class WarmRuntimeTests(unittest.TestCase):
    def test_runtime_stays_loaded_until_explicit_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"runtime-test-model"
            source = root / "source.gguf"
            source.write_bytes(data)
            manifest = manifest_for(data)
            cache = WarmModelCache(root / "models")
            cache.install(source, manifest)

            binary = root / "llama-server"
            binary.write_text(FAKE_SERVER)
            binary.chmod(0o755)

            manager = WarmRuntimeManager(
                root / "lab.sqlite3", cache, root / "logs",
                readiness_timeout=10,
            )
            runtime = manager.start(
                "tiny", manifest, binary, port=18471, threads=2,
                context_length=1024,
            )
            self.assertTrue(runtime["running"])
            self.assertEqual(runtime["state"], "ready")

            observed = manager.status("tiny")
            self.assertTrue(observed["running"])
            self.assertEqual(observed["model_id"], manifest["model_id"])

            stopped = manager.stop("tiny")
            self.assertFalse(stopped["running"])
            self.assertEqual(stopped["state"], "stopped")

    def test_rejects_model_for_another_worker_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"runtime-test-model"
            source = root / "source.gguf"
            source.write_bytes(data)
            manifest = manifest_for(data)
            manifest["architectures"] = ["aarch64" if platform.machine().lower() not in {"aarch64", "arm64"} else "x86_64"]
            cache = WarmModelCache(root / "models")
            cache.install(source, manifest)
            manager = WarmRuntimeManager(root / "lab.sqlite3", cache, root / "logs")
            binary = root / "llama-server"
            binary.write_text(FAKE_SERVER)
            binary.chmod(0o755)
            with self.assertRaises(WarmLabError):
                manager.start("wrong-arch", manifest, binary, port=18474,
                              threads=1, context_length=512)

    def test_rejects_public_bind_and_gpu_runtime_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"runtime-test-model"
            source = root / "source.gguf"
            source.write_bytes(data)
            manifest = manifest_for(data)
            cache = WarmModelCache(root / "models")
            cache.install(source, manifest)
            manager = WarmRuntimeManager(root / "lab.sqlite3", cache, root / "logs")
            binary = root / "llama-server"
            binary.write_text(FAKE_SERVER)
            binary.chmod(0o755)

            with self.assertRaises(WarmLabError):
                manager.start("public", manifest, binary, port=18472,
                              threads=1, context_length=512, host="0.0.0.0")
            wrong_name = root / "llama-server-gpu"
            wrong_name.write_text(FAKE_SERVER)
            wrong_name.chmod(0o755)
            with self.assertRaises(WarmLabError):
                manager.start("gpu", manifest, wrong_name, port=18473,
                              threads=1, context_length=512)


if __name__ == "__main__":
    unittest.main()
