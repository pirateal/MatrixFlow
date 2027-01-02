#!/usr/bin/env python3
import tempfile, unittest
from pathlib import Path
from worker_pool import WorkerPool

class WorkerPoolTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.pool=WorkerPool(str(Path(self.tmp.name)/"pool.sqlite3"),lease_seconds=30)
    def tearDown(self): self.tmp.cleanup()

    def test_register_and_list_workers(self):
        result=self.pool.register("agent-01","architect","qwen2.5:1.5b")
        self.assertEqual(result["status"],"online")
        self.assertEqual(self.pool.list_workers()[0]["model"],"qwen2.5:1.5b")

    def test_invalid_worker_id_rejected(self):
        with self.assertRaises(ValueError): self.pool.register("../bad","role","model")

    def test_create_job_requires_online_worker(self):
        with self.assertRaisesRegex(ValueError,"no online workers"): self.pool.create_job("hello")
        self.pool.register("a1","reviewer","tiny")
        job=self.pool.create_job("hello")
        self.assertEqual(job["worker_id"],"a1")

    def test_worker_claims_and_streams_job(self):
        self.pool.register("a1","reviewer","tiny")
        history=[{"role":"user","content":"Remember the previous design."},
                 {"role":"assistant","content":"I will keep that context."}]
        job=self.pool.create_job("say hello","a1",history)
        claimed=self.pool.claim("a1")
        self.assertEqual(claimed["job_id"],job["job_id"])
        self.assertEqual(claimed["history"],history)
        self.pool.append_chunk("a1",job["job_id"],"hello ")
        self.pool.append_chunk("a1",job["job_id"],"world")
        snapshot=self.pool.get_job(job["job_id"],0)
        self.assertEqual(snapshot["response"],"hello world")
        self.assertEqual(len(snapshot["chunks"]),2)
        done=self.pool.complete("a1",job["job_id"])
        self.assertEqual(done["status"],"complete")
        self.assertEqual(done["response"],"hello world")
        self.assertEqual(self.pool.list_workers()[0]["status"],"online")

    def test_worker_cannot_write_another_workers_job(self):
        self.pool.register("a1","one","tiny")
        self.pool.register("a2","two","tiny")
        job=self.pool.create_job("hello","a1")
        self.pool.claim("a1")
        with self.assertRaisesRegex(ValueError,"not leased"):
            self.pool.append_chunk("a2",job["job_id"],"intrusion")

    def test_job_not_claimed_twice_while_leased(self):
        self.pool.register("a1","one","tiny")
        self.pool.register("a2","two","tiny")
        job=self.pool.create_job("hello","a1")
        self.assertIsNotNone(self.pool.claim("a1"))
        self.assertIsNone(self.pool.claim("a1"))
        self.assertIsNone(self.pool.claim("a2"))

    def test_incremental_chunk_cursor(self):
        self.pool.register("a1","one","tiny")
        job=self.pool.create_job("hello","a1")
        self.pool.claim("a1")
        self.pool.append_chunk("a1",job["job_id"],"a")
        first=self.pool.get_job(job["job_id"])
        last_id=first["chunks"][-1]["id"]
        self.pool.append_chunk("a1",job["job_id"],"b")
        later=self.pool.get_job(job["job_id"],last_id)
        self.assertEqual([c["content"] for c in later["chunks"]],["b"])

    def test_queued_job_reassigned_when_worker_goes_offline(self):
        self.pool.register("a1","first","tiny")
        self.pool.register("a2","backup","tiny")
        job=self.pool.create_job("hello","a1")
        with self.pool.connect() as db:
            db.execute("UPDATE pool_workers SET last_seen=0 WHERE worker_id='a1'")
        claimed=self.pool.claim("a2")
        self.assertEqual(claimed["job_id"],job["job_id"])
        self.assertEqual(claimed["worker_id"],"a2")

    def test_failure_is_reported(self):
        self.pool.register("a1","one","tiny")
        job=self.pool.create_job("hello","a1")
        self.pool.claim("a1")
        result=self.pool.complete("a1",job["job_id"],"model failed")
        self.assertEqual(result["status"],"failed")
        self.assertEqual(result["error"],"model failed")

    def test_heartbeat_extends_owned_job_lease(self):
        self.pool.register("a1","one","tiny")
        job=self.pool.create_job("hello","a1")
        self.pool.claim("a1")
        self.assertTrue(self.pool.heartbeat("a1",job["job_id"]))
        self.assertFalse(self.pool.heartbeat("a2",job["job_id"]))

if __name__=="__main__": unittest.main()
