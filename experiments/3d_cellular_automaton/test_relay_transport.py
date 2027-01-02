import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from relay_transport import FrameReceiver, encode_frame


class RelayTransportTests(unittest.TestCase):
    def setUp(self):
        self.key = b"test-only-shared-key"
        self.receiver = FrameReceiver(
            key=self.key, run_id="ca-run-42", local_peer="worker-b",
            expected_peers={"worker-a"},
        )

    def test_authenticated_halo_round_trip(self):
        payload = bytes(range(128))
        frame = encode_frame(
            key=self.key, run_id="ca-run-42", generation=3,
            source="worker-a", destination="worker-b", sequence=0,
            payload=payload,
        )
        header, body = self.receiver.decode(frame)
        self.assertEqual(body, payload)
        self.assertEqual(header["generation"], 3)
        self.assertEqual(header["type"], "halo")

    def test_tampered_payload_is_rejected(self):
        frame = encode_frame(
            key=self.key, run_id="ca-run-42", generation=0,
            source="worker-a", destination="worker-b", sequence=0,
            payload=b"boundary-face",
        )
        damaged = frame[:-1] + bytes([frame[-1] ^ 1])
        with self.assertRaisesRegex(ValueError, "digest_mismatch|authentication_failed"):
            self.receiver.decode(damaged)

    def test_wrong_destination_is_rejected(self):
        frame = encode_frame(
            key=self.key, run_id="ca-run-42", generation=0,
            source="worker-a", destination="worker-c", sequence=0,
            payload=b"x",
        )
        with self.assertRaisesRegex(ValueError, "destination_mismatch"):
            self.receiver.decode(frame)

    def test_replayed_frame_is_rejected(self):
        frame = encode_frame(
            key=self.key, run_id="ca-run-42", generation=0,
            source="worker-a", destination="worker-b", sequence=0,
            payload=b"x",
        )
        self.receiver.decode(frame)
        with self.assertRaisesRegex(ValueError, "replay"):
            self.receiver.decode(frame)

    def test_non_monotonic_sequence_is_rejected(self):
        first = encode_frame(
            key=self.key, run_id="ca-run-42", generation=1,
            source="worker-a", destination="worker-b", sequence=4,
            payload=b"one",
        )
        second = encode_frame(
            key=self.key, run_id="ca-run-42", generation=1,
            source="worker-a", destination="worker-b", sequence=3,
            payload=b"two",
        )
        self.receiver.decode(first)
        with self.assertRaisesRegex(ValueError, "sequence_replay"):
            self.receiver.decode(second)


if __name__ == "__main__":
    unittest.main()
