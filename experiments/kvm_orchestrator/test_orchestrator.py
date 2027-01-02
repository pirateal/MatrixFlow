#!/usr/bin/env python3
import json,tempfile,threading,unittest
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from orchestrator import ApiServer,Orchestrator,OrchestrationError

def host(hid,arch="x86_64",cpu=8,mem=16384,disk=100000,kvm=True):
 return {"host_id":hid,"architecture":arch,"total_vcpus":cpu,"total_memory_mb":mem,"total_storage_mb":disk,"kvm_usable":kvm}
class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.s=Orchestrator(Path(self.tmp.name)/"state.sqlite3")
 def test_architecture_aware_placement(self):
  self.s.register_host(host("arm","aarch64")); self.s.register_host(host("x86"))
  p=self.s.plan_cluster({"cluster_id":"mix","nodes":[{"vm_id":"vm-x","architecture":"x86_64","vcpus":2,"memory_mb":2048,"disk_mb":4096},{"vm_id":"vm-a","architecture":"aarch64","vcpus":2,"memory_mb":2048,"disk_mb":4096}]})
  self.assertEqual({x["vm_id"]:x["host_id"] for x in p["placements"]},{"vm-x":"x86","vm-a":"arm"})
 def test_dry_run_commit_and_idempotent_replay(self):
  self.s.register_host(host("h",cpu=4)); req={"cluster_id":"c","nodes":[{"vm_id":"a","vcpus":2,"memory_mb":2048,"disk_mb":4096}]}
  self.s.plan_cluster(req); self.assertEqual(self.s.inventory()[0]["reserved"]["vcpus"],0)
  first=self.s.plan_cluster(req,True); second=self.s.plan_cluster(req,True)
  self.assertFalse(first["idempotent_replay"]); self.assertTrue(second["idempotent_replay"])
  self.assertEqual(self.s.inventory()[0]["reserved"]["vcpus"],2)
 def test_capacity_and_release(self):
  self.s.register_host(host("small",cpu=2,mem=2048,disk=4096))
  self.s.plan_cluster({"cluster_id":"one","nodes":[{"vm_id":"a","vcpus":2,"memory_mb":1024,"disk_mb":2048}]},True)
  with self.assertRaises(OrchestrationError):
   self.s.plan_cluster({"cluster_id":"two","nodes":[{"vm_id":"b","vcpus":1,"memory_mb":512,"disk_mb":512}]},True)
  self.assertEqual(self.s.release_cluster("one")["released_reservations"],1)
 def test_kvm_requirement(self):
  self.s.register_host(host("no-kvm",kvm=False))
  with self.assertRaisesRegex(OrchestrationError,"insufficient compatible"):
   self.s.plan_cluster({"cluster_id":"blocked","nodes":[{"vm_id":"vm","vcpus":1,"memory_mb":512,"disk_mb":512}]})
 def test_cluster_spec_conflict(self):
  self.s.register_host(host("h")); req={"cluster_id":"fixed","nodes":[{"vm_id":"vm","vcpus":1,"memory_mb":512,"disk_mb":512}]}
  self.s.plan_cluster(req,True); req["nodes"][0]["vcpus"]=2
  with self.assertRaisesRegex(OrchestrationError,"different VM specification"): self.s.plan_cluster(req,True)
 def test_authenticated_http_api(self):
  server=ApiServer(("127.0.0.1",0),self.s,"s"*32); threading.Thread(target=server.serve_forever,daemon=True).start()
  self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
  url=f"http://127.0.0.1:{server.server_port}/v1/hosts"; data=json.dumps(host("api")).encode()
  with self.assertRaises(HTTPError) as e: urlopen(Request(url,data=data,method="POST"))
  self.assertEqual(e.exception.code,401)
  response=urlopen(Request(url,data=data,method="POST",headers={"Authorization":"Bearer "+"s"*32}))
  self.assertEqual(json.loads(response.read())["host_id"],"api")
if __name__=="__main__": unittest.main(verbosity=2)
