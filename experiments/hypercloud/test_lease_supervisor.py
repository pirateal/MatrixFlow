#!/usr/bin/env python3
import sqlite3
import tempfile
import unittest
from pathlib import Path

from lease_supervisor import HostLeaseSupervisor


class FakeManager:
    def __init__(self):
        self.records=[{"vm_id":"vm-a","running":True,"state":"running"},
                      {"vm_id":"vm-b","running":False,"state":"stopped"}]
        self.stopped=[]
    def list(self):
        return [dict(row) for row in self.records]
    def stop(self,vm_id):
        self.stopped.append(vm_id)
        for row in self.records:
            if row["vm_id"]==vm_id:
                row["running"]=False; row["state"]="stopped"
        return {"vm_id":vm_id,"running":False,"state":"stopped"}


class HostLeaseSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.db=self.root/"lease.sqlite3"
        with sqlite3.connect(self.db) as conn:
            conn.execute("""CREATE TABLE worker_execution_lease(
                worker_id TEXT PRIMARY KEY,epoch INTEGER,lease_id TEXT,sequence INTEGER,
                revoked INTEGER,updated_at REAL,expires_at_boot REAL,boot_id TEXT)""")
        self.manager=FakeManager()
        self.now=[100.0]
        self.supervisor=HostLeaseSupervisor(self.db,self.root/"vm.sqlite3",self.root/"logs","worker-a",
            manager=self.manager,clock=lambda:self.now[0],boot_id="boot-a")

    def tearDown(self):
        self.temp.cleanup()

    def put_lease(self,*,revoked=0,expires=110.0,boot="boot-a"):
        with sqlite3.connect(self.db) as conn:
            conn.execute("INSERT OR REPLACE INTO worker_execution_lease VALUES(?,?,?,?,?,?,?,?)",
                ("worker-a",4,"lease-identity-0004",2,revoked,1.0,expires,boot))

    def test_valid_lease_keeps_running_guest(self):
        self.put_lease()
        result=self.supervisor.tick()
        self.assertTrue(result["authorized"])
        self.assertEqual(self.manager.stopped,[])

    def test_expired_lease_stops_managed_guest(self):
        self.put_lease(expires=99.0)
        result=self.supervisor.tick()
        self.assertFalse(result["authorized"])
        self.assertEqual(result["stopped"],["vm-a"])
        self.assertTrue(result["complete"])

    def test_revoked_lease_stops_managed_guest(self):
        self.put_lease(revoked=1)
        result=self.supervisor.tick()
        self.assertEqual(result["reason"],"lease revoked")
        self.assertEqual(self.manager.stopped,["vm-a"])

    def test_changed_host_boot_generation_stops_stale_guest(self):
        self.put_lease(boot="previous-boot")
        result=self.supervisor.tick()
        self.assertEqual(result["reason"],"host boot generation changed")
        self.assertEqual(self.manager.stopped,["vm-a"])

    def test_missing_lease_fails_closed_and_stops_guest(self):
        result=self.supervisor.tick()
        self.assertEqual(result["reason"],"lease record absent")
        self.assertEqual(self.manager.stopped,["vm-a"])

    def test_stop_failure_is_reported_not_marked_authorized(self):
        self.put_lease(expires=99.0)
        self.manager.stop=lambda vm_id: (_ for _ in ()).throw(RuntimeError("stop failed"))
        result=self.supervisor.tick()
        self.assertFalse(result["authorized"])
        self.assertEqual(result["failures"][0]["vm_id"],"vm-a")


if __name__=="__main__":
    unittest.main()
