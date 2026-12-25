import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hf_activation_io import (
    load_projection_activations,
    load_projection_activation_split,
    sha256_file,
)


class ActivationIOTests(unittest.TestCase):
    def make_dataset(self, root: Path, *, revision="a" * 40, model_hash="b" * 64):
        root.mkdir(parents=True, exist_ok=True)
        arrays = {
            "gate_proj": np.ones((12, 6), dtype=np.float32),
            "up_proj": np.full((12, 6), 2.0, dtype=np.float32),
            "down_proj": np.full((12, 16), 3.0, dtype=np.float32),
        }
        split_arrays = {}
        split_metadata = {}
        for name, value in arrays.items():
            train = value[:8].copy()
            holdout = value[8:].copy()
            split_arrays[f"{name}_train"] = train
            split_arrays[f"{name}_holdout"] = holdout
            split_metadata[name] = {
                "train_shape": list(train.shape),
                "holdout_shape": list(holdout.shape),
                "train_rows": int(train.shape[0]),
                "holdout_rows": int(holdout.shape[0]),
                "features": int(value.shape[1]),
            }
        archive = root / "activations.npz"
        np.savez_compressed(archive, **arrays, **split_arrays)
        manifest = {
            "experiment": "pass44_smollm2_layer15_forward_activations",
            "model_revision": revision,
            "model_file_sha256": model_hash,
            "layer_index": 15,
            "activation_file_sha256": sha256_file(archive),
            "prompt_split": {
                "method": "fixed disjoint prompt split; first two-thirds train, final one-third holdout",
                "train_prompt_indices": [0, 1],
                "holdout_prompt_indices": [2],
                "train_prompt_count": 2,
                "holdout_prompt_count": 1,
                "projections": split_metadata,
            },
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



    def test_loads_disjoint_train_holdout_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "activation-data"
            arrays, _ = self.make_dataset(root)
            train, holdout, manifest = load_projection_activation_split(
                root, "gate_proj", 6,
                expected_model_revision="a" * 40,
                expected_model_file_sha256="b" * 64,
            )
            np.testing.assert_array_equal(train, arrays["gate_proj"][:8])
            np.testing.assert_array_equal(holdout, arrays["gate_proj"][8:])
            split = manifest["prompt_split"]
            self.assertEqual(split["train_prompt_indices"], [0, 1])
            self.assertEqual(split["holdout_prompt_indices"], [2])

    def test_rejects_missing_or_overlapping_prompt_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "activation-data"
            self.make_dataset(root)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["prompt_split"]["holdout_prompt_indices"] = [1]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disjoint"):
                load_projection_activation_split(
                    root, "gate_proj", 6,
                    expected_model_revision="a" * 40,
                    expected_model_file_sha256="b" * 64,
                )


    def test_loads_balanced_pass49_activation_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "activation-data"
            self.make_dataset(root)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            train_indices = [i for i in range(40) if i % 5 != 4]
            holdout_indices = [i for i in range(40) if i % 5 == 4]
            manifest["experiment"] = "pass49_smollm2_layer15_balanced_activation_capture"
            manifest["prompt_split"]["method"] = (
                "balanced topic-group split; four training prompts and one holdout prompt per five-prompt domain group"
            )
            manifest["prompt_split"]["train_prompt_indices"] = train_indices
            manifest["prompt_split"]["holdout_prompt_indices"] = holdout_indices
            manifest["prompt_split"]["train_prompt_count"] = 32
            manifest["prompt_split"]["holdout_prompt_count"] = 8
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            train, holdout, loaded_manifest = load_projection_activation_split(
                root, "gate_proj", 6,
                expected_model_revision="a" * 40,
                expected_model_file_sha256="b" * 64,
            )
            self.assertEqual(train.shape, (8, 6))
            self.assertEqual(holdout.shape, (4, 6))
            self.assertEqual(len(loaded_manifest["prompt_split"]["train_prompt_indices"]), 32)
            self.assertEqual(len(loaded_manifest["prompt_split"]["holdout_prompt_indices"]), 8)
            self.assertEqual(
                loaded_manifest["prompt_split"]["method"],
                "balanced topic-group split; four training prompts and one holdout prompt per five-prompt domain group",
            )

if __name__ == "__main__":
    unittest.main(verbosity=2)
