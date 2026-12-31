import unittest
from mfnf_run_evidence import reconcile


def sample():
    return {
        "expected_workers": 2,
        "controller": {"status":"success","rendezvous_published":True,"pool_ready":True},
        "workers": [
            {"worker_id":"w1","status":"success","authenticated":True,"bytes_sent":10,"bytes_received":10,"sha256":"a"*64,"transport":"authenticated_relay"},
            {"worker_id":"w2","status":"success","authenticated":True,"bytes_sent":10,"bytes_received":10,"sha256":"b"*64,"transport":"authenticated_relay"},
        ],
    }


class ReconcileTests(unittest.TestCase):
    def test_complete_relay_qualifies_relay_only(self):
        r = reconcile(sample())
        self.assertTrue(r["qualified_pool"])
        self.assertEqual(r["transport_class"], "authenticated_relay")
        self.assertFalse(r["direct_connectivity"])
        self.assertFalse(r["distributed_acceleration"])

    def test_controller_failure_overrides_successful_workers(self):
        x = sample(); x["controller"]["status"] = "failure"
        r = reconcile(x)
        self.assertFalse(r["qualified_pool"])
        self.assertIn("controller_job_not_successful", r["errors"])

    def test_missing_rendezvous_fails(self):
        x = sample(); x["controller"]["rendezvous_published"] = False
        self.assertFalse(reconcile(x)["qualified_pool"])

    def test_missing_pool_ready_fails(self):
        x = sample(); x["controller"]["pool_ready"] = False
        self.assertFalse(reconcile(x)["qualified_pool"])

    def test_duplicate_worker_identity_fails(self):
        x = sample(); x["workers"][1]["worker_id"] = "w1"
        self.assertFalse(reconcile(x)["qualified_pool"])

    def test_missing_reverse_bytes_fails(self):
        x = sample(); x["workers"][0]["bytes_received"] = 0
        self.assertFalse(reconcile(x)["qualified_pool"])

    def test_invalid_digest_fails(self):
        x = sample(); x["workers"][0]["sha256"] = "bad"
        self.assertFalse(reconcile(x)["qualified_pool"])

    def test_direct_requires_all_workers_direct(self):
        x = sample()
        for w in x["workers"]: w["transport"] = "direct_tcp"
        r = reconcile(x)
        self.assertTrue(r["qualified_pool"])
        self.assertTrue(r["direct_connectivity"])

    def test_mixed_transport_never_claims_direct(self):
        x = sample(); x["workers"][0]["transport"] = "direct_tcp"
        r = reconcile(x)
        self.assertFalse(r["direct_connectivity"])
        self.assertEqual(r["transport_class"], "mixed_or_unqualified")

    def test_worker_count_mismatch_fails(self):
        x = sample(); x["workers"].pop()
        self.assertFalse(reconcile(x)["qualified_pool"])

    def test_invalid_top_level_rejected(self):
        with self.assertRaises(TypeError): reconcile([])
