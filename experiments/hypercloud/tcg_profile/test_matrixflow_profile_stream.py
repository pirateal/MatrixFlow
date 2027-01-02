import json
import tempfile
import unittest
from pathlib import Path

from matrixflow_profile_stream import extract

class ProfileStreamTests(unittest.TestCase):
    def test_extracts_only_a_complete_safe_prefix(self):
        disasm = [
            "eor x0, x0, x0, lsl #13",
            "eor x0, x0, x0, lsr #7",
            "and x6, x0, #0xff",
            "and w1, w0, #0xff",
            "add w1, w1, #0x11",
            "eor x0, x0, x0, lsl #17",
            "eor x3, x0, x2",
            "and x1, x1, #0xff",
            "ldr x4, [x5, x6, lsl #3]",
            "b.ne #0x400670",
        ]
        row = {"type": "tb", "pc": "0x400670", "executions": 999,
               "instructions": [{"pc": hex(0x400670 + i * 4), "disasm": x,
                                 "bytes": "00000000"}
                                for i, x in enumerate(disasm)]}
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "profile.jsonl"
            output = Path(td) / "stream.h"
            config = Path(td) / "dispatch.h"
            source.write_text(json.dumps(row) + "\n", encoding="utf-8")
            _, window = extract(source, output, minimum=8, limit=8,
                                dispatch_config_path=config)
            header = output.read_text(encoding="utf-8")
            dispatch = config.read_text(encoding="utf-8")
        self.assertEqual(window["instruction_count"], 8)
        self.assertIn("MF_G_EOR_LSL", header)
        self.assertIn("MF_G_EOR_LSR", header)
        self.assertIn("MF_G_AND", header)
        self.assertEqual(header.count("UINT64_C("), 11)
        self.assertIn("MF_DECODED_GUEST_START_PC UINT64_C(4195952)", header)
        self.assertIn("MF_DECODED_GUEST_RESUME_PC UINT64_C(4195984)", header)
        self.assertIn("MF_QEMU_MATRIXFLOW_START_PC UINT64_C(0x400670)", dispatch)
        self.assertIn("MF_QEMU_MATRIXFLOW_RESUME_PC UINT64_C(0x400690)", dispatch)
        self.assertIn("MF_QEMU_MATRIXFLOW_EXPECTED_WORD_COUNT 8", dispatch)
        self.assertGreater(len(dispatch.splitlines()), 8)

if __name__ == "__main__":
    unittest.main(verbosity=2)
