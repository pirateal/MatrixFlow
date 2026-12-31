import tempfile, unittest
from pathlib import Path
from pool_manager import HardwarePool

def inv(arch="x86_64",l3=64*1024*1024):
    return {"cpu":{"architecture":arch,"cache":[{"level":3,"size_bytes":l3}]}}

class InitialWorkerAffinityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.pool=HardwarePool(Path(self.tmp.name)/"pool.db",active_capacity=2,
            standby_capacity=1,heartbeat_timeout=10,lease_seconds=5)
        self.pool.register("worker-a",inv(),["fp4.vector_add"],now=100)
        self.pool.register("worker-b",inv(),["fp4.vector_add"],now=100)
    def tearDown(self): self.tmp.cleanup()
    def test_initial_affinity_then_reassignment_after_lease_loss(self):
        self.pool.submit("affinity","fp4.vector_add",{},{"initial_worker_id":"worker-a"},now=101)
        self.assertIsNone(self.pool.claim("worker-b",now=102))
        first=self.pool.claim("worker-a",now=102)
        self.assertIsNotNone(first)
        self.assertEqual(self.pool.fail("worker-a","affinity",first["lease_token"],"simulated loss",now=103)["status"],"queued")
        second=self.pool.claim("worker-b",now=104)
        self.assertIsNotNone(second)
        self.assertEqual(second["task_id"],"affinity")
        self.assertEqual(second["attempt"],2)

if __name__=="__main__": unittest.main()
