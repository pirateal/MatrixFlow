import tempfile
import unittest
from pathlib import Path

from distributed_cli import (
    compute_partition, initialize_artifact, merge_partitions, verify_artifact,
)


class DistributedArtifactPipelineTests(unittest.TestCase):
    def test_two_generations_across_eight_worker_tasks(self):
        size, grid = 8, (2, 2, 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "state-g0.bin"
            initialize_artifact(size, 17, 18, str(state))
            for generation in (1, 2):
                parts = root / f"parts-g{generation}"
                parts.mkdir()
                for bz in range(2):
                    for by in range(2):
                        for bx in range(2):
                            coord = (bx, by, bz)
                            key = f"{bx}-{by}-{bz}"
                            compute_partition(
                                str(state), size, grid, coord,
                                str(parts / f"part-{key}.bin"),
                                str(parts / f"meta-{key}.json"),
                            )
                next_state = root / f"state-g{generation}.bin"
                merge_partitions(str(parts), size, grid, str(next_state),
                                 str(root / f"merge-g{generation}.json"))
                state = next_state
            result = verify_artifact(str(state), size, 2, 17, 18)
            self.assertTrue(result["exact_match"])
            self.assertEqual(result["cells"], size ** 3)


if __name__ == "__main__":
    unittest.main()
