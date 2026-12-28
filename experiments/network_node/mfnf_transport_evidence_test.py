#!/usr/bin/env python3
import unittest

from mfnf_transport_evidence import qualify_transport


def good(path="direct_tcp"):
    return {
        "path": path,
        "authenticated": True,
        "encrypted": True,
        "a_to_b": True,
        "b_to_a": True,
        "full_duplex": True,
        "sha256_verified": True,
        "bytes_a_to_b": 4096,
        "bytes_b_to_a": 4096,
    }


class TransportEvidenceTests(unittest.TestCase):
    def test_direct_requires_all_evidence(self):
        result = qualify_transport(good())
        self.assertEqual(result["qualification"], "direct_tcp_bidirectional")
        self.assertTrue(result["direct_connectivity"])

    def test_direct_timeout_cannot_qualify(self):
        report = good()
        report["a_to_b"] = False
        result = qualify_transport(report)
        self.assertEqual(result["qualification"], "unqualified")
        self.assertFalse(result["direct_connectivity"])
        self.assertIn("missing_or_failed:a_to_b", result["reasons"])

    def test_one_way_reply_is_not_reverse_initiation(self):
        report = good()
        report["b_to_a"] = False
        result = qualify_transport(report)
        self.assertFalse(result["direct_connectivity"])

    def test_relay_can_qualify_but_not_as_direct(self):
        result = qualify_transport(good("relay"))
        self.assertEqual(result["qualification"], "authenticated_relayed_bidirectional")
        self.assertFalse(result["direct_connectivity"])

    def test_overlay_is_not_claimed_as_direct_tcp(self):
        result = qualify_transport(good("authenticated_overlay"))
        self.assertEqual(result["qualification"], "authenticated_relayed_bidirectional")
        self.assertFalse(result["direct_connectivity"])

    def test_artifact_is_storage_handoff_only(self):
        result = qualify_transport({"path": "artifact"})
        self.assertEqual(result["qualification"], "artifact_handoff_only")
        self.assertFalse(result["direct_connectivity"])

    def test_missing_integrity_fails_closed(self):
        report = good()
        report["sha256_verified"] = False
        self.assertEqual(qualify_transport(report)["qualification"], "unqualified")

    def test_zero_byte_direction_fails_closed(self):
        report = good()
        report["bytes_b_to_a"] = 0
        self.assertEqual(qualify_transport(report)["qualification"], "unqualified")

    def test_unknown_path_fails_closed(self):
        result = qualify_transport({"path": "magic"})
        self.assertEqual(result["qualification"], "unqualified")
        self.assertFalse(result["direct_connectivity"])

    def test_non_object_report_is_rejected(self):
        with self.assertRaises(TypeError):
            qualify_transport([])


if __name__ == "__main__":
    unittest.main(verbosity=2)
