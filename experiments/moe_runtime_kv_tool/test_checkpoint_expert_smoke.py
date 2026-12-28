import unittest

import numpy as np

from checkpoint_expert_smoke import decode_safetensors_array
from checkpoint_metadata import CheckpointMetadataError, safetensors_header_from_bytes

class ExpertDecodeTests(unittest.TestCase):
    def test_decode_bf16_values(self):
        # BF16 encodes 1.0 as 0x3f80 and -2.0 as 0xc000.
        payload = np.array([0x3F80, 0xC000], dtype="<u2").tobytes()
        decoded = decode_safetensors_array(payload, "BF16", [2])
        np.testing.assert_array_equal(decoded, np.array([1.0, -2.0], dtype=np.float32))

    def test_reject_unsupported_dtype(self):
        with self.assertRaises(CheckpointMetadataError):
            decode_safetensors_array(b"\0\0", "I16", [1])

    def test_reject_bad_data_offsets(self):
        import json
        import struct
        header = {"bad.weight": {
            "dtype": "BF16", "shape": [2], "data_offsets": [4, 3]
        }}
        payload = json.dumps(header).encode()
        with self.assertRaises(CheckpointMetadataError):
            safetensors_header_from_bytes(struct.pack("<Q", len(payload)) + payload)

if __name__ == "__main__":
    unittest.main()
