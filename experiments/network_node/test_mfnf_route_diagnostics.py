import unittest
from mfnf_route_diagnostics import address_scope, classify_connection_failure, parse_ip_route_get, safe_diagnostic

class RouteDiagnosticsTests(unittest.TestCase):
    def test_private_route_is_summarized(self):
        r = parse_ip_route_get("10.20.0.8 via 10.20.0.1 dev eth0 src 10.20.0.4", "10.20.0.8")
        self.assertTrue(r.route_present)
        self.assertTrue(r.interface_present)
        self.assertEqual((r.destination_scope, r.gateway_scope, r.source_scope), ("private", "private", "private"))
        self.assertNotIn("10.20.0.", str(r.safe_dict()))

    def test_unreachable_route(self):
        r = parse_ip_route_get("RTNETLINK answers: Network is unreachable", "192.0.2.4")
        self.assertFalse(r.route_present)
        self.assertEqual(r.destination_scope, "reserved")

    def test_address_scopes(self):
        self.assertEqual(address_scope("8.8.8.8"), "global")
        self.assertEqual(address_scope("127.0.0.1"), "loopback")

    def test_failure_categories(self):
        cases = {
            "Temporary failure in name resolution": "dns_resolution",
            "Network is unreachable": "no_route",
            "No route to host": "no_route",
            "Connection refused": "active_reject",
            "timed out": "timeout_or_filtered",
            "Permission denied": "local_policy_or_permission",
            "Address family not supported": "address_family_mismatch",
            "unexpected failure": "other_or_unclassified",
        }
        for msg, expected in cases.items():
            with self.subTest(msg=msg):
                self.assertEqual(classify_connection_failure(msg), expected)

    def test_safe_report_redacts_raw_data(self):
        r = parse_ip_route_get("10.0.0.2 dev eth0 src 10.0.0.1", "10.0.0.2")
        report = safe_diagnostic(r, "connect to 10.0.0.2 timed out")
        rendered = str(report)
        self.assertNotIn("10.0.0.", rendered)
        self.assertNotIn("connect to", rendered)
        self.assertFalse(report["raw_addresses_retained"])
        self.assertFalse(report["raw_error_retained"])

    def test_missing_route_fails_closed(self):
        r = parse_ip_route_get("", "203.0.113.8")
        self.assertFalse(r.route_present)
        self.assertEqual(r.gateway_scope, "unknown")

if __name__ == "__main__":
    unittest.main()
