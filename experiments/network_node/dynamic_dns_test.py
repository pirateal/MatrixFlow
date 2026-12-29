#!/usr/bin/env python3
import base64
import builtins
import json
import unittest

import dynamic_dns as ddns


PUBLIC_A = "203.0.113.7"


class DynamicDnsTests(unittest.TestCase):
    def test_private_and_reserved_addresses_are_refused(self):
        for address in ("127.0.0.1", "10.0.0.2", "192.168.1.2", "169.254.1.1"):
            with self.subTest(address=address):
                with self.assertRaises(ddns.DDNSError):
                    ddns.validate_address(address)
        with self.assertRaises(ddns.DDNSError):
            ddns.validate_address("2001:db8::1", 6)

    def test_detector_requires_two_of_three_and_accepts_majority(self):
        calls = []
        values = {
            ddns.PUBLIC_IP_ENDPOINTS[4][0]: "8.8.8.8",
            ddns.PUBLIC_IP_ENDPOINTS[4][1]: "8.8.8.8",
            ddns.PUBLIC_IP_ENDPOINTS[4][2]: "1.1.1.1",
        }
        detected = ddns.detect_public_ip(4, fetch=lambda url: calls.append(url) or values[url])
        self.assertEqual(detected, "8.8.8.8")
        self.assertEqual(len(calls), 3)

    def test_detector_fails_closed_on_disagreement(self):
        values = {
            ddns.PUBLIC_IP_ENDPOINTS[4][0]: "8.8.8.8",
            ddns.PUBLIC_IP_ENDPOINTS[4][1]: "1.1.1.1",
            ddns.PUBLIC_IP_ENDPOINTS[4][2]: "9.9.9.9",
        }
        with self.assertRaisesRegex(ddns.DDNSError, "disagree"):
            ddns.detect_public_ip(4, fetch=lambda url: values[url])

    def test_detector_fails_if_only_one_resolver_works(self):
        def fetch(url):
            if url == ddns.PUBLIC_IP_ENDPOINTS[4][0]:
                return "8.8.8.8"
            raise OSError("offline")
        with self.assertRaisesRegex(ddns.DDNSError, "fewer than two"):
            ddns.detect_public_ip(4, fetch=fetch)

    def test_cloudflare_refuses_wrong_host_record_id_before_patch(self):
        calls = []
        def request(url, **kwargs):
            calls.append((url, kwargs))
            return json.dumps({"success": True, "result": {
                "name": "other.example.org", "type": "A", "content": "198.51.100.8"
            }})
        with self.assertRaisesRegex(ddns.DDNSError, "does not match"):
            ddns._cloudflare_update("matrix.example.org", "8.8.8.8", {
                "CF_API_TOKEN": "fake", "CF_ZONE_ID": "zone", "CF_RECORD_ID": "record"
            }, request)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1].get("method", "GET"), "GET")

    def test_cloudflare_skips_identical_record(self):
        def request(url, **kwargs):
            return json.dumps({"success": True, "result": {
                "name": "matrix.example.org", "type": "A", "content": "8.8.8.8"
            }})
        result = ddns._cloudflare_update("matrix.example.org", "8.8.8.8", {
            "CF_API_TOKEN": "fake", "CF_ZONE_ID": "zone", "CF_RECORD_ID": "record"
        }, request)
        self.assertEqual(result.status, "unchanged")
        self.assertFalse(result.changed)

    def test_cloudflare_patches_and_verifies_exact_record(self):
        calls = []
        def request(url, **kwargs):
            calls.append((url, kwargs))
            if len(calls) == 1:
                return json.dumps({"success": True, "result": {
                    "name": "matrix.example.org", "type": "A", "content": "198.51.100.2"
                }})
            self.assertEqual(kwargs["method"], "PATCH")
            payload = json.loads(kwargs["data"])
            self.assertEqual(payload["content"], "8.8.8.8")
            self.assertEqual(payload["ttl"], 120)
            return json.dumps({"success": True, "result": {
                "name": "matrix.example.org", "type": "A", "content": "8.8.8.8"
            }})
        result = ddns._cloudflare_update("matrix.example.org", "8.8.8.8", {
            "CF_API_TOKEN": "fake", "CF_ZONE_ID": "zone", "CF_RECORD_ID": "record"
        }, request)
        self.assertEqual(result.status, "updated")
        self.assertEqual(len(calls), 2)

    def test_duckdns_uses_correct_family_and_does_not_echo_secret(self):
        seen = {}
        def request(url, **kwargs):
            seen["url"] = url
            return "OK"
        result = ddns._duckdns_update("mfnode.duckdns.org", "8.8.8.8", {
            "DUCKDNS_TOKEN": "top-secret"
        }, request)
        self.assertEqual(result.provider, "duckdns")
        self.assertEqual(result.status, "accepted")
        self.assertIsNone(result.changed)
        self.assertIn("domains=mfnode", seen["url"])
        self.assertIn("ip=8.8.8.8", seen["url"])
        self.assertIn("top-secret", seen["url"])  # provider protocol requires a query token
        self.assertNotIn("top-secret", result.detail)

    def test_duckdns_rejects_provider_failure(self):
        with self.assertRaisesRegex(ddns.DDNSError, "rejected"):
            ddns._duckdns_update("mfnode.duckdns.org", "8.8.8.8", {
                "DUCKDNS_TOKEN": "fake"
            }, lambda *a, **k: "KO")

    def test_desec_preserves_other_address_family(self):
        seen = {}
        def request(url, **kwargs):
            seen["url"] = url
            seen["headers"] = kwargs["headers"]
            return "good"
        result = ddns._desec_update("node.example.org", "8.8.8.8", {
            "DESEC_TOKEN": "fake-token"
        }, request)
        self.assertIn("myipv4=8.8.8.8", seen["url"])
        self.assertIn("myipv6=preserve", seen["url"])
        self.assertEqual(seen["headers"]["Authorization"], "Token fake-token")
        self.assertEqual(result.status, "updated")

    def test_desec_rejects_unexpected_body(self):
        with self.assertRaisesRegex(ddns.DDNSError, "did not confirm"):
            ddns._desec_update("node.example.org", "8.8.8.8", {
                "DESEC_TOKEN": "fake-token"
            }, lambda *a, **k: "authentication failed")

    def test_noip_uses_ddns_key_basic_auth_and_user_agent(self):
        seen = {}
        def request(url, **kwargs):
            seen["headers"] = kwargs["headers"]
            return "good 8.8.8.8"
        result = ddns._noip_update("node.example.org", "8.8.8.8", {
            "NOIP_DDNS_USERNAME": "ddns-user",
            "NOIP_DDNS_PASSWORD": "ddns-secret",
            "NOIP_USER_AGENT": "MatrixFlow Node/0.1 admin@example.org",
        }, request)
        auth = seen["headers"]["Authorization"].split(" ", 1)[1]
        self.assertEqual(base64.b64decode(auth).decode(), "ddns-user:ddns-secret")
        self.assertIn("MatrixFlow Node/0.1", seen["headers"]["User-Agent"])
        self.assertEqual(result.status, "updated")
        self.assertNotIn("ddns-secret", result.detail)

    def test_noip_rejects_badauth(self):
        with self.assertRaisesRegex(ddns.DDNSError, "badauth"):
            ddns._noip_update("node.example.org", "8.8.8.8", {
                "NOIP_DDNS_USERNAME": "u", "NOIP_DDNS_PASSWORD": "p",
                "NOIP_USER_AGENT": "MatrixFlow Node/0.1 admin@example.org",
            }, lambda *a, **k: "badauth")

    def test_update_rejects_unknown_provider_and_private_ip(self):
        with self.assertRaises(ddns.DDNSError):
            ddns.update("unknown", "node.example.org", "8.8.8.8", {})
        with self.assertRaises(ddns.DDNSError):
            ddns.update("desec", "node.example.org", "192.168.1.1",
                        {"DESEC_TOKEN": "fake"})

    def test_cli_dry_run_never_calls_provider(self):
        output = []
        original = builtins.print
        try:
            ddns.print = lambda value: output.append(value)
            code = ddns.main(["--provider", "desec", "--hostname", "node.example.org",
                              "--ip", "8.8.8.8", "--dry-run"])
        finally:
            ddns.print = original
        self.assertEqual(code, 0)
        record = json.loads(output[0])
        self.assertEqual(record["status"], "dry_run")
        self.assertFalse(record["changed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
