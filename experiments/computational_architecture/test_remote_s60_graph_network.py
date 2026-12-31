import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NETWORK = ROOT.parent / "network_node"
sys.path.insert(0, str(NETWORK))

from remote_s60_graph import run_local_integration


class RemoteS60GraphNetworkTests(unittest.TestCase):
    def test_two_workers_exchange_typed_graph_and_intermediate_results(self):
        run_local_integration()


if __name__ == "__main__":
    unittest.main()
