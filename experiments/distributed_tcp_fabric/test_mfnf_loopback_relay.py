import unittest
from mfnf_loopback_relay import run

class RelayIntegrationTests(unittest.TestCase):
    def test_two_workers_exchange_and_compute_tile(self):
        run()

if __name__ == "__main__":
    unittest.main()
