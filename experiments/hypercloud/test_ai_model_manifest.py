import hashlib
import os
import tempfile
import unittest

from ai_inference.model_manifest import ManifestError, validate_manifest, verify_artifact


def manifest_for(data=b"tiny test model"):
    return {
        "model_id": "example/tiny-instruct",
        "source_repo": "example/tiny-instruct-gguf",
        "revision": "a" * 40,
        "model_format": "gguf",
        "quantization": "Q4_K_M",
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "runtime": "llama.cpp",
        "runtime_version": "b4000",
        "tokenizer": "example/tiny-instruct/tokenizer",
        "chat_template_sha256": "b" * 64,
        "context_length": 2048,
        "memory_bytes": 1024 * 1024,
        "architectures": ["x86_64", "aarch64"],
        "license": "Apache-2.0",
        "runtime_features": ["chat", "completion"],
    }


class ModelManifestTests(unittest.TestCase):
    def test_valid_manifest_is_normalized(self):
        result = validate_manifest(manifest_for())
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["architectures"], ["aarch64", "x86_64"])
        self.assertEqual(result["revision"], "a" * 40)

    def test_rejects_mutable_revision(self):
        value = manifest_for()
        value["revision"] = "main"
        with self.assertRaisesRegex(ManifestError, "immutable"):
            validate_manifest(value)

    def test_rejects_bad_digest(self):
        value = manifest_for()
        value["sha256"] = "not-a-digest"
        with self.assertRaisesRegex(ManifestError, "sha256"):
            validate_manifest(value)

    def test_rejects_unknown_fields_and_credentials(self):
        value = manifest_for()
        value["access_token"] = "must-not-be-stored"
        with self.assertRaisesRegex(ManifestError, "unknown"):
            validate_manifest(value)

    def test_rejects_unsupported_architecture(self):
        value = manifest_for()
        value["architectures"] = ["x86_64", "cuda"]
        with self.assertRaisesRegex(ManifestError, "architectures"):
            validate_manifest(value)

    def test_rejects_boolean_size(self):
        value = manifest_for()
        value["size_bytes"] = True
        with self.assertRaisesRegex(ManifestError, "size_bytes"):
            validate_manifest(value)

    def test_verifies_artifact_digest_and_size(self):
        data = b"tiny test model"
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(data)
            path = handle.name
        try:
            result = verify_artifact(path, manifest_for(data))
            self.assertTrue(result["verified"])
            self.assertEqual(result["size_bytes"], len(data))
        finally:
            os.unlink(path)

    def test_rejects_artifact_digest_mismatch(self):
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(b"tampered model")
            path = handle.name
        try:
            with self.assertRaisesRegex(ManifestError, "SHA-256"):
                verify_artifact(path, manifest_for(b"expected model"))
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
