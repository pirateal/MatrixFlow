import tempfile,unittest
from pathlib import Path
from intelligence_fabric import IntelligenceFabric
class IntelligenceFabricTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
  self.fabric=IntelligenceFabric(Path(self.tmp.name)/"fabric.db",0.20)
  self.inventory={"architecture":"x86_64","logical_cpus":8,"memory_mb":8192,"l3_cache_bytes":67108864}
  self.services=[{"service_id":"worker-1:llm","service_type":"llm","capabilities":["research","code"],"cpu_cores":1.0,"memory_mb":1024}]
 def test_register_snapshot_and_persistent_task_completion(self):
  self.fabric.register_worker("worker-1",self.inventory,self.services)
  self.fabric.submit("t1","investigate",{"question":"cache"},"research",1.0,512,"user",10)
  task=self.fabric.claim("worker-1"); self.assertEqual(task["task_id"],"t1")
  self.fabric.complete("worker-1","t1",task["lease_token"],{"finding":"test"})
  self.assertEqual(self.fabric.snapshot()["task_counts"]["completed"],1)
  reopened=IntelligenceFabric(Path(self.tmp.name)/"fabric.db")
  self.assertEqual(reopened.snapshot()["task_counts"]["completed"],1)
 def test_research_budget_reserves_user_capacity(self):
  self.fabric.register_worker("worker-1",self.inventory,self.services)
  self.fabric.submit("research-1","research",{},"research",2.0,128,"research")
  self.fabric.submit("user-1","user",{},"research",1.0,128,"user")
  self.assertEqual(self.fabric.claim("worker-1")["task_id"],"user-1")
 def test_lease_is_worker_and_token_bound(self):
  self.fabric.register_worker("worker-1",self.inventory,self.services)
  self.fabric.register_worker("worker-2",self.inventory,[dict(self.services[0],service_id="worker-2:llm")])
  self.fabric.submit("t1","test",{},"research",1.0,128,"user"); task=self.fabric.claim("worker-1")
  with self.assertRaises(PermissionError): self.fabric.complete("worker-2","t1",task["lease_token"],{})
  with self.assertRaises(PermissionError): self.fabric.complete("worker-1","t1","wrong",{})
 def test_scheduler_respects_aggregate_cpu_and_memory(self):
  self.fabric.register_worker("worker-1",self.inventory,self.services)
  self.fabric.submit("heavy-1","heavy",{},"research",5.0,5000,"user",10)
  self.fabric.submit("heavy-2","heavy",{},"research",5.0,5000,"user",9)
  self.assertEqual(self.fabric.claim("worker-1")["task_id"],"heavy-1")
  self.assertIsNone(self.fabric.claim("worker-1"))
 def test_agent_events_are_addressed(self):
  self.fabric.send_event("t1","agent-a","agent-b","finding",{"summary":"ready"})
  self.assertEqual(self.fabric.read_events("agent-b")[0]["payload"]["summary"],"ready")
  self.assertEqual(self.fabric.read_events("agent-c"),[])
 def test_rejects_unsafe_inventory_and_oversized_payload(self):
  with self.assertRaises(ValueError):
   self.fabric.register_worker("bad",{"architecture":"x86","logical_cpus":2,"memory_mb":1024},[])
  self.fabric.register_worker("worker-1",self.inventory,self.services)
  with self.assertRaises(ValueError):
   self.fabric.submit("large","test",{"data":"x"*50000},"research",1,128,"user")
if __name__=="__main__": unittest.main()
