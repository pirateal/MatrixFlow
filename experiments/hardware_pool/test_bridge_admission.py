import threading
import unittest

from pool_fabric import PoolBridgeController
from reverse_tcp_bridge import BridgeController
from virtual_port_map import VirtualPortRegistry


class BridgeAdmissionModeTests(unittest.TestCase):
    def _arguments(self):
        workers = ["worker-a", "worker-b"]
        return {
            "workers": workers,
            "repo": "local/matrixflow-test",
            "run_id": "local-run",
            "branch": "local",
            "head_sha": "local-sha",
            "certfile": "/unused/test-controller.crt",
            "keyfile": "/unused/test-controller.key",
            "source_workers": workers,
            "routes": {"worker-a": "worker-b", "worker-b": "worker-a"},
            "expected_reports": 1,
            "auth_validator": lambda *args: None,
            "port": 0,
            "virtual_ports": VirtualPortRegistry(workers),
        }

    def test_generic_bridge_keeps_all_peer_admission_default(self):
        controller = BridgeController(**self._arguments())
        try:
            self.assertFalse(controller.incremental_welcome)
            self.assertFalse(controller.ready.is_set())
        finally:
            controller.server.server_close()

    def test_hardware_pool_opts_into_incremental_admission(self):
        controller = PoolBridgeController(
            **self._arguments(),
            manager=object(),
            registered_event=threading.Event(),
            registration_lock=threading.Lock(),
        )
        try:
            self.assertTrue(controller.incremental_welcome)
            self.assertFalse(controller.ready.is_set())
        finally:
            controller.server.server_close()


if __name__ == "__main__":
    unittest.main()
