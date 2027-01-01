import hashlib
import unittest

from ai_inference.inference_router import NoReplicaAvailable, select_replica


def model_manifest():
    return {
        "model_id": "example/tiny-instruct",
        "source_repo": "example/tiny-instruct-gguf",
        "revision": "a" * 40,
        "model_format": "gguf",
        "quantization": "Q4_K_M",
        "sha256": hashlib.sha256(b"model").hexdigest(),
        "size_bytes": 5,
        "runtime": "llama.cpp",
        "runtime_version": "b4000",
        "tokenizer": "example/tokenizer",
        "chat_template_sha256": "b" * 64,
        "context_length": 2048,
        "memory_bytes": 1024,
        "architectures": ["x86_64", "aarch64"],
        "license": "Apache-2.0",
    }


def replica(worker, active, rate=10.0, **overrides):
    value = {
        "worker_id": worker,
        "model_id": "example/tiny-instruct",
        "model_sha256": hashlib.sha256(b"model").hexdigest(),
        "runtime": "llama.cpp",
        "runtime_version": "b4000",
        "architecture": "x86_64",
        "state": "ready",
        "free_memory_bytes": 4096,
        "active_requests": active,
        "max_concurrency": 4,
        "decode_tokens_per_second": rate,
    }
    value.update(overrides)
    return value


class InferenceRouterTests(unittest.TestCase):
    def test_selects_least_loaded_compatible_replica(self):
        selected = select_replica(model_manifest(), [
            replica("worker-b", 3),
            replica("worker-a", 1),
        ])
        self.assertEqual(selected["worker_id"], "worker-a")

    def test_uses_decode_rate_as_tie_breaker(self):
        selected = select_replica(model_manifest(), [
            replica("worker-a", 1, rate=8),
            replica("worker-b", 1, rate=12),
        ])
        self.assertEqual(selected["worker_id"], "worker-b")

    def test_rejects_stale_model_digest(self):
        with self.assertRaises(NoReplicaAvailable):
            select_replica(model_manifest(), [
                replica("worker-a", 0, model_sha256="0" * 64),
            ])

    def test_rejects_unhealthy_or_saturated_replicas(self):
        with self.assertRaises(NoReplicaAvailable):
            select_replica(model_manifest(), [
                replica("worker-a", 0, state="loading"),
                replica("worker-b", 4),
            ])

    def test_rejects_insufficient_memory(self):
        with self.assertRaises(NoReplicaAvailable):
            select_replica(model_manifest(), [
                replica("worker-a", 0, free_memory_bytes=100),
            ])

    def test_can_constrain_architecture(self):
        value = replica("worker-arm", 0, architecture="aarch64")
        selected = select_replica(model_manifest(), [value], required_architecture="aarch64")
        self.assertEqual(selected["architecture"], "aarch64")

    def test_rejects_architecture_not_in_manifest(self):
        with self.assertRaisesRegex(ValueError, "not supported"):
            select_replica(model_manifest(), [], required_architecture="riscv64")


if __name__ == "__main__":
    unittest.main()
