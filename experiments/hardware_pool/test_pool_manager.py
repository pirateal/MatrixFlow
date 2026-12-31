import tempfile, unittest
from pathlib import Path
from pool_manager import HardwarePool

def inv(arch="x86_64",l3=64*1024*1024):
    return {"cpu":{"architecture":arch,"cache":[{"level":3,"size_bytes":l3}]}}

class PoolManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.pool=HardwarePool(Path(self.tmp.name)/"pool.db",active_capacity=2,
          standby_capacity=2,heartbeat_timeout=10,lease_seconds=5)
    def tearDown(self): self.tmp.cleanup()
    def add(self,w,arch="x86_64",l3=64*1024*1024,now=100):
        return self.pool.register(w,inv(arch,l3),["fp4.vector_add","system.inspect"],now)
    def test_active_and_standby_admission(self):
        self.assertEqual(self.add("a")["role"],"active")
        self.assertEqual(self.add("b")["role"],"active")
        self.assertEqual(self.add("c")["role"],"standby")
        self.assertEqual(self.add("d")["role"],"standby")
        with self.assertRaises(RuntimeError): self.add("e")
    def test_preferred_architecture_admission_is_independent_of_join_order(self):
        pool=HardwarePool(Path(self.tmp.name)/"preferred-arch.db",active_capacity=2,
          standby_capacity=2,heartbeat_timeout=10,lease_seconds=5,
          preferred_active_architecture="x86_64")
        # ARM nodes deliberately register before x86. They must occupy standby
        # slots rather than consuming the active capacity.
        self.assertEqual(pool.register("arm-first",inv("aarch64"),["fp4.vector_add"],now=100)["role"],"standby")
        self.assertEqual(pool.register("x86-first",inv("x86_64"),["fp4.vector_add"],now=101)["role"],"active")
        self.assertEqual(pool.register("arm-second",inv("aarch64"),["fp4.vector_add"],now=102)["role"],"standby")
        self.assertEqual(pool.register("x86-second",inv("x86_64"),["fp4.vector_add"],now=103)["role"],"active")
        snapshot=pool.snapshot(now=104)
        active={w["architecture"] for w in snapshot["workers"] if w["role"]=="active" and w["status"]=="online"}
        standby={w["architecture"] for w in snapshot["workers"] if w["role"]=="standby" and w["status"]=="online"}
        self.assertEqual(active,{"x86_64"})
        self.assertEqual(standby,{"aarch64"})

    def test_claim_requires_active_role_and_capability(self):
        self.add("a"); self.add("b"); self.add("c")
        self.pool.submit("t1","fp4.vector_add",{"x":1},now=101)
        self.assertIsNone(self.pool.claim("c",now=102))
        lease=self.pool.claim("a",now=102)
        self.assertEqual(lease["task_id"],"t1")
        self.assertEqual(self.pool.complete("a","t1",lease["lease_token"],{"ok":True},now=103)["status"],"completed")
    def test_completion_is_idempotent_but_rejects_conflicting_result(self):
        self.add("a")
        self.pool.submit("once","fp4.vector_add",{},now=101)
        lease=self.pool.claim("a",now=102)
        result={"status":"success","output":{"sha256":"abc"}}
        first=self.pool.complete("a","once",lease["lease_token"],result,now=103)
        duplicate=self.pool.complete("a","once",lease["lease_token"],result,now=104)
        self.assertEqual(duplicate["status"],"completed")
        self.assertEqual(duplicate["result"],first["result"])
        with self.assertRaises(PermissionError):
            self.pool.complete("a","once",lease["lease_token"],{"status":"success","output":{"sha256":"different"}},now=105)

    def test_requirements_select_matching_worker(self):
        self.add("x86","x86_64",32*1024*1024)
        self.add("arm","aarch64",128*1024*1024)
        self.pool.submit("arm-task","fp4.vector_add",{},{"architecture":"aarch64","min_l3_cache_bytes":100*1024*1024},now=101)
        self.assertIsNone(self.pool.claim("x86",now=102))
        self.assertEqual(self.pool.claim("arm",now=102)["task_id"],"arm-task")
    def test_stale_lease_recovered_and_standby_promoted(self):
        self.add("a"); self.add("b"); self.add("c")
        self.pool.submit("t1","fp4.vector_add",{},now=101)
        lease=self.pool.claim("a",now=102)
        self.pool.heartbeat("c",now=112)
        snap=self.pool.snapshot(now=113)
        self.assertEqual(snap["pool"]["active_online"],1)
        self.assertEqual(snap["pool"]["standby_online"],0)
        self.assertEqual(self.pool.worker("c")["role"],"active")
        self.assertEqual(self.pool.task("t1")["status"],"queued")
        with self.assertRaises(PermissionError):
            self.pool.complete("a","t1",lease["lease_token"],{"late":True},now=114)
    def test_failed_task_retries_with_new_lease(self):
        self.add("a")
        self.pool.submit("retry","fp4.vector_add",{},max_attempts=2,now=101)
        first=self.pool.claim("a",now=102)
        self.assertEqual(self.pool.fail("a","retry",first["lease_token"],"transient",now=103)["status"],"queued")
        second=self.pool.claim("a",now=104)
        self.assertNotEqual(first["lease_token"],second["lease_token"])
        self.assertEqual(self.pool.fail("a","retry",second["lease_token"],"bad",now=105)["status"],"failed")
    def test_ai_chat_lease_recovers_only_on_promoted_model_worker(self):
        pool=HardwarePool(Path(self.tmp.name)/"ai-pool.db",active_capacity=1,
          standby_capacity=1,heartbeat_timeout=10,lease_seconds=5,
          preferred_active_architecture="x86_64")
        pool.register("ai-primary",inv("x86_64"),["ai.chat","system.inspect"],now=100)
        pool.register("ai-standby",inv("aarch64"),["ai.chat","system.inspect"],now=100)
        requirements={"initial_worker_id":"ai-primary","recovery_only_promoted":True,
                      "test_drop_worker_id":"ai-primary"}
        pool.submit("ai-job","ai.chat",{"prompt":"return a token"},requirements,now=101)
        first=pool.claim("ai-primary",now=102)
        self.assertEqual(first["task_id"],"ai-job")
        self.assertEqual(first["requirements"],requirements)
        self.assertIsNone(pool.claim("ai-standby",now=103))
        # The primary stops heartbeating. The standby is promoted and the
        # abandoned AI lease becomes eligible for a new attempt.
        pool.heartbeat("ai-standby",now=113)
        second=pool.claim("ai-standby",now=114)
        self.assertIsNotNone(second)
        self.assertEqual(second["task_id"],"ai-job")
        self.assertEqual(second["attempt"],2)
        self.assertEqual(second["requirements"],requirements)
        completed=pool.complete("ai-standby","ai-job",second["lease_token"],
                                {"status":"success","output":{"response":"READY"}},now=115)
        self.assertEqual(completed["status"],"completed")
        self.assertEqual(completed["worker_id"],"ai-standby")

    def test_duplicate_task_id_rejected(self):
        self.pool.submit("same","fp4.vector_add",{},now=100)
        with self.assertRaises(ValueError): self.pool.submit("same","fp4.vector_add",{},now=101)
    def test_stale_worker_cannot_claim(self):
        self.add("a",now=100)
        self.pool.submit("t","fp4.vector_add",{},now=101)
        self.assertIsNone(self.pool.claim("a",now=111))
    def test_concurrent_claims_do_not_duplicate_task(self):
        from concurrent.futures import ThreadPoolExecutor
        self.add("a"); self.add("b")
        self.pool.submit("one","fp4.vector_add",{},now=101)
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures=[executor.submit(self.pool.claim,w,now=102) for w in ("a","b")]
            claims=[future.result() for future in futures]
        self.assertEqual(sum(claim is not None for claim in claims),1)

    def test_database_restart_preserves_workers_and_queued_tasks(self):
        self.add("persistent")
        self.pool.submit("survives-restart","fp4.vector_add",{"a":[1]},now=101)
        reopened=HardwarePool(Path(self.tmp.name)/"pool.db",active_capacity=2,
          standby_capacity=2,heartbeat_timeout=10,lease_seconds=5)
        self.assertEqual(reopened.worker("persistent")["role"],"active")
        lease=reopened.claim("persistent",now=102)
        self.assertEqual(lease["task_id"],"survives-restart")
        self.assertEqual(lease["payload"],{"a":[1]})

    def test_snapshot_and_event_audit(self):
        self.add("a")
        self.pool.submit("t","fp4.vector_add",{},now=101)
        snap=self.pool.snapshot(now=102)
        self.assertEqual(snap["pool"]["active_online"],1)
        self.assertIn("worker_registered",[e["event"] for e in snap["recent_events"]])
        self.assertIn("task_submitted",[e["event"] for e in snap["recent_events"]])

if __name__=="__main__": unittest.main()
