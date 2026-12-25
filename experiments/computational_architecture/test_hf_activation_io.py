import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hf_activation_io import load_projection_activations, sha256_file


class ActivationIOTests(unittest.TestCase):
    def make_dataset(self, root: Path, *, revision="a" * 40, model_hash="b" * 64):
        root.mkdir(parents=True, exist_ok=True)
        arrays = {
            "gate_proj": np.ones((12, 6), dtype=np.float32),
            "up_proj": np.full((12, 6), 2.0, dtype=np.float32),
            "down_proj": np.full((12, 16), 3.0, dtype=np.float32),
        }
        archive = root / "activations.npz"
        np.savez_compressed(archive, **arrays)
        manifest = {
            "experiment": "pass44_smollm2_layer15_forward_activations",
            "model_revision": revision,
            "model_file_sha256": model_hash,
            "layer_index": 15,
            "activation_file_sha256": sha256_file(archive),
            "projections": {
                name: {"shape": list(value.shape)} for name, value in arrays.items()
            },
        }
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return arrays, manifest

    def test_loads_projection_and_verifies_weight_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "activation-data"
            arrays, manifest = self.make_dataset(root)
            loaded, actual_manifest = load_projection_activations(
                root, "gate_proj", 6,
                expected_model_revision="a" * 40,
                expected_model_file_sha256="b" * 64,
            )
            np.testing.assert_array_equal(loaded, arrays["gate_proj"])
            self.assertEqual(actual_manifest["activation_file_sha256"], manifest["activation_file_sha256"])

    def test_rejects_different_model_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "activation-data"
            self.make_dataset(root)
            with self.assertRaisesRegex(ValueError, "revision"):
                load_projection_activations(
                    root, "gate_proj", 6,
                    expected_model_revision="c" * 40,
                    expected_model_file_sha256="b" * 64,
                )

    def test_rejects_wrong_projection_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "activation-data"
            self.make_dataset(root)
            with self.assertRaisesRegex(ValueError, "shape"):
                load_projection_activations(
                    root, "gate_proj", 1536,
                    expected_model_revision="a" * 40,
                    expected_model_file_sha256="b" * 64,
                )

    def test_rejects_corrupt_activation_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "activation-data"
            self.make_dataset(root)
            with (root / "activations.npz").open("ab") as stream:
                stream.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_projection_activations(
                    root, "gate_proj", 6,
                    expected_model_revision="a" * 40,
                    expected_model_file_sha256="b" * 64,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
