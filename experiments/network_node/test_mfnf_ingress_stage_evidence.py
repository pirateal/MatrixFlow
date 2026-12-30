import unittest

from mfnf_ingress_stage_evidence import REQUIRED, classify_ingress_stage


def sample(**overrides):
    value = {key: False for key in REQUIRED}
    value.update(overrides)
    return value


class IngressStageEvidenceTests(unittest.TestCase):
    def test_tunnel_start_failure(self):
        result = classify_ingress_stage(sample())
        self.assertEqual(result["next_stage"], "tunnel_start")

    def test_hostname_publication_failure(self):
        result = classify_ingress_stage(classify_base(tunnel_process_started=True))
        self.assertEqual(result["next_stage"], "hostname_publication")

    def test_dns_failure(self):
        result = classify_ingress_stage(sample(tunnel_process_started=True, hostname_published=True))
        self.assertEqual(result["next_stage"], "dns_resolution")

    def test_doh_can_satisfy_dns_stage(self):
        result = classify_ingress_stage(sample(tunnel_process_started=True, hostname_published=True, doh_resolved=True))
        self.assertEqual(result["next_stage"], "ingress_reachability")

    def test_resolved_but_unreachable(self):
        result = classify_ingress_stage(sample(tunnel_process_started=True, hostname_published=True, system_dns_resolved=True))
        self.assertEqual(result["next_stage"], "ingress_reachability")

    def test_missing_controller_record(self):
        result = classify_ingress_stage(sample(tunnel_process_started=True, hostname_published=True, system_dns_resolved=True, tcp_443_reachable=True))
        self.assertEqual(result["next_stage"], "controller_publication")

    def test_ready_only_means_worker_discovery_next(self):
        result = classify_ingress_stage(sample(tunnel_process_started=True, hostname_published=True, system_dns_resolved=True, tcp_443_reachable=True, controller_record_published=True))
        self.assertEqual(result["next_stage"], "worker_discovery")
        self.assertFalse(result["qualified_direct_connectivity"])
        self.assertFalse(result["qualified_overlay"])

    def test_rejects_missing_or_extra_keys(self):
        with self.assertRaises(ValueError):
            classify_ingress_stage({})
        with self.assertRaises(ValueError):
            classify_ingress_stage(sample(extra=True))

    def test_rejects_non_boolean_values(self):
        value = sample()
        value["doh_resolved"] = 1
        with self.assertRaises(ValueError):
            classify_ingress_stage(value)

    def test_rejects_non_dict(self):
        with self.assertRaises(TypeError):
            classify_ingress_stage([])


def classify_base(**kwargs):
    return sample(**kwargs)


if __name__ == "__main__":
    unittest.main()
