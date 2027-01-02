#!/usr/bin/env python3
import json, tempfile, threading, time, unittest, urllib.error, urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from server import AssistantStore, make_handler
from worker_pool import WorkerPool

TOKEN="test-worker-token-"+"x"*40

class WorkerApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        db=str(Path(self.tmp.name)/"assistant.sqlite3")
        self.store=AssistantStore(db)
        self.pool=WorkerPool(db)
        handler=make_handler(self.store,None,"",time.monotonic(),public_mode=True,
                             worker_pool=self.pool,worker_token=TOKEN)
        self.httpd=ThreadingHTTPServer(("127.0.0.1",0),handler)
        self.thread=threading.Thread(target=self.httpd.serve_forever,daemon=True)
        self.thread.start()
        self.base="http://127.0.0.1:%d"%self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown();self.httpd.server_close();self.thread.join(timeout=2);self.tmp.cleanup()

    def call(self,method,path,body=None,token=None):
        raw=json.dumps(body).encode() if body is not None else None
        headers={"Content-Type":"application/json"}
        if token: headers["Authorization"]="Bearer "+token
        req=urllib.request.Request(self.base+path,data=raw,method=method,headers=headers)
        with urllib.request.urlopen(req,timeout=5) as response:return response.status,json.loads(response.read())

    def test_worker_registration_job_stream_and_dashboard_poll(self):
        status,registered=self.call("POST","/api/v1/worker/register",
          {"worker_id":"agent-01","role":"reviewer","model":"qwen2.5:1.5b"},TOKEN)
        self.assertEqual(status,201)
        history=[{"role":"user","content":"Keep the response concise."}]
        status,created=self.call("POST","/api/v1/agents/jobs",
          {"worker_id":"agent-01","prompt":"Review a cache-local design","history":history})
        self.assertEqual(status,202);job_id=created["job"]["job_id"]
        status,claimed=self.call("GET","/api/v1/worker/claim?worker_id=agent-01",token=TOKEN)
        self.assertEqual(claimed["job"]["job_id"],job_id)
        self.assertEqual(claimed["job"]["history"],history)
        self.call("POST","/api/v1/worker/chunk",
          {"worker_id":"agent-01","job_id":job_id,"content":"Streaming answer"},TOKEN)
        status,snapshot=self.call("GET","/api/v1/agents/jobs/"+job_id)
        self.assertEqual(snapshot["job"]["response"],"Streaming answer")
        self.call("POST","/api/v1/worker/complete",
          {"worker_id":"agent-01","job_id":job_id,"metrics":{"model":"qwen2.5:1.5b","tokens_per_second":24.5,"time_to_first_token_ms":850}},TOKEN)
        _,finished=self.call("GET","/api/v1/agents/jobs/"+job_id)
        self.assertEqual(finished["job"]["status"],"complete")
        self.assertEqual(finished["job"]["metrics"]["tokens_per_second"],24.5)

    def test_worker_switches_to_scoped_session_token(self):
        _,registered=self.call("POST","/api/v1/worker/register",
          {"worker_id":"agent-02","role":"performance","model":"tiny"},TOKEN)
        session=registered["agent"]["session_token"]
        job=self.pool.create_job("hello","agent-02")
        _,claimed=self.call("GET","/api/v1/worker/claim?worker_id=agent-02",token=session)
        self.assertEqual(claimed["job"]["job_id"],job["job_id"])
        self.call("POST","/api/v1/worker/chunk",
          {"worker_id":"agent-02","job_id":job["job_id"],"content":"secure"},session)
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.call("POST","/api/v1/worker/chunk",
              {"worker_id":"agent-01","job_id":job["job_id"],"content":"wrong owner"},session)
        self.assertEqual(error.exception.code,403)

    def test_bad_worker_token_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.call("POST","/api/v1/worker/register",
              {"worker_id":"agent-01","role":"reviewer","model":"tiny"},"bad-token")
        self.assertEqual(error.exception.code,401)

    def test_dashboard_lists_registered_agents(self):
        self.pool.register("agent-01","architect","tiny")
        _,result=self.call("GET","/api/v1/agents")
        self.assertEqual(result["agents"][0]["worker_id"],"agent-01")
        self.assertTrue(result["worker_pool_enabled"])

if __name__=="__main__":unittest.main()
