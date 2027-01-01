import hashlib
import unittest
from pool import HardwarePool
from worker import WorkerRuntime, hardware_inventory, mandelbrot_tile, validate_task

class HardwareInventoryTests(unittest.TestCase):
    def test_inventory_schema(self):
        item=hardware_inventory()
        self.assertEqual(item["schema_version"],1)
        self.assertTrue(item["cpu"]["architecture"])
        self.assertIsInstance(item["cpu"]["logical_cpus"],int)
        self.assertIn("cache",item["cpu"])
        self.assertIn("memory",item)
        self.assertIn("network_interfaces",item)
    def test_worker_ready_and_bounded_capabilities(self):
        worker=WorkerRuntime("test-worker")
        self.assertEqual(worker.status,"ready")
        self.assertEqual(worker.capabilities,["system.inspect","fp4.vector_add","mandelbrot.tile"])
        self.assertEqual(worker.heartbeat()["worker_id"],"test-worker")
    def test_system_inspect(self):
        result=WorkerRuntime("inspect-worker").execute({"task_id":"inspect-1","capability":"system.inspect"})
        self.assertEqual(result["status"],"success")
        self.assertEqual(result["output"]["inventory"]["worker_id"],"inspect-worker")
    def test_fp4_add_and_digest(self):
        task={"task_id":"fp4-1","capability":"fp4.vector_add",
              "payload":{"a":[15,1,7,8,0],"b":[1,2,9,8,15]}}
        result=WorkerRuntime("fp4-worker").execute(task)
        self.assertEqual(result["status"],"success")
        self.assertEqual(result["output"]["values"],[0,3,0,0,15])
        self.assertEqual(result["output"]["carry_count"],3)
        packed=bytes.fromhex(result["output"]["packed_hex"])
        self.assertEqual(result["output"]["sha256"],hashlib.sha256(packed).hexdigest())
    def test_mandelbrot_tile_is_deterministic_and_bounded(self):
        payload={"full_width":64,"full_height":64,"x0":0,"y0":0,
                 "width":32,"height":32,"max_iter":80}
        first=mandelbrot_tile(payload)
        second=mandelbrot_tile(payload)
        self.assertEqual(first,second)
        self.assertEqual(first["pixels"],1024)
        result=WorkerRuntime("mandel-worker").execute({
            "task_id":"mandel-1","capability":"mandelbrot.tile","payload":payload})
        self.assertEqual(result["status"],"success")
        self.assertEqual(result["output"]["sha256"],first["sha256"])
    def test_mandelbrot_tile_rejects_out_of_bounds(self):
        with self.assertRaises(ValueError):
            mandelbrot_tile({"full_width":64,"full_height":64,"x0":60,"y0":0,
                "width":8,"height":8,"max_iter":80})
    def test_unknown_capability_rejected(self):
        with self.assertRaises(PermissionError):
            validate_task({"task_id":"bad-1","capability":"shell.run","payload":{"cmd":"id"}})
    def test_invalid_fp4_rejected(self):
        result=WorkerRuntime("fp4-worker").execute({"task_id":"bad-fp4","capability":"fp4.vector_add",
          "payload":{"a":[0,16],"b":[0,1]}})
        self.assertEqual(result["status"],"failed")
    def test_pool_dispatch_by_architecture(self):
        pool=HardwarePool(); x86=WorkerRuntime("x86-worker"); arm=WorkerRuntime("arm-worker")
        arm.inventory["cpu"]["architecture"]="aarch64"
        pool.register(x86); pool.register(arm)
        result=pool.dispatch({"task_id":"arm-inspect","capability":"system.inspect"},architecture="aarch64")
        self.assertEqual(result["status"],"success")
        self.assertEqual(result["selected_worker"],"arm-worker")
    def test_duplicate_identity_rejected(self):
        pool=HardwarePool(); pool.register(WorkerRuntime("same"))
        with self.assertRaises(ValueError): pool.register(WorkerRuntime("same"))
    def test_cache_constraint_fails_closed(self):
        pool=HardwarePool(); pool.register(WorkerRuntime("small-cache"))
        with self.assertRaises(LookupError): pool.select("fp4.vector_add",minimum_l3_bytes=10**15)

if __name__=="__main__": unittest.main()
