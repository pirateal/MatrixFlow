import unittest

from console_protocol import (
    feedback_record, module_rows, normalize_endpoint, object_row, redact_endpoint,
)


class ConsoleProtocolTests(unittest.TestCase):
    def test_normalizes_cloudflare_https_to_wss(self):
        self.assertEqual(
            normalize_endpoint("https://host.example/session/key"),
            "wss://host.example/session/key",
        )

    def test_accepts_wss_without_rewriting_path(self):
        self.assertEqual(
            normalize_endpoint("wss://host.example/a/b?mode=1"),
            "wss://host.example/a/b?mode=1",
        )

    def test_rejects_incomplete_or_unsafe_url(self):
        for value in ("", "host.example/path", "ftp://host.example/x",
                      "wss://user:pass@host.example/x", "wss://host.example/x#fragment"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_endpoint(value)

    def test_module_rows_keep_all_roles_and_states(self):
        rows = module_rows({"modules": {
            "vision": {"ready": True, "connected": True, "model": "detector",
                       "capabilities": ["boxes", "cpu"]},
            "reasoning": {"ready": False, "connected": False},
        }})
        self.assertEqual([row["role"] for row in rows], ["reasoning", "vision"])
        self.assertEqual(rows[0]["state"], "OFFLINE")
        self.assertEqual(rows[1]["state"], "READY")
        self.assertEqual(rows[1]["capabilities"], "boxes, cpu")

    def test_object_row_formats_confidence_and_position(self):
        row = object_row({
            "track_id": "obj_1", "class": "person", "confidence": 0.9173,
            "relative_region": "center_middle", "screen_center": [320, 240],
            "motion": "right", "track_age_frames": 8,
        })
        self.assertEqual(row, ("obj_1", "person", "0.917", "center_middle",
                               "320, 240", "right", "8"))

    def test_feedback_is_local_annotation_and_carries_frame_reference(self):
        record = feedback_record("session-a", {
            "frame_id": 17, "goal": "Observe movement", "summary": "one visible object", "objects": [{"track_id": "x"}]
        }, "matched", "looks right")
        self.assertEqual(record["frame_id"], 17)
        self.assertEqual(record["goal"], "Observe movement")
        self.assertEqual(record["effect"], "local_annotation_only")
        self.assertEqual(record["source"], "human_operator")

    def test_redacts_exact_session_endpoint(self):
        secret = "wss://host.example/private-token"
        self.assertEqual(redact_endpoint("failed " + secret, secret),
                         "failed <session-endpoint>")


if __name__ == "__main__":
    unittest.main()
