#!/usr/bin/env python3
"""Live CPU Ollama -> remote worker daemon -> authenticated controller qualification."""
from __future__ import annotations
import os, subprocess, sys, tempfile, threading, time, unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from server import AssistantStore, make_handler
from worker_pool import WorkerPool

TOKEN="live-worker-test-"+"k"*40
EXPECTED="MATRIXFLOW_REMOTE_WORKER_OK"

@unittest.skipUnless(os.environ.get("MATRIXFLOW_RUN_LIVE_WORKER_TEST") == "1",
                     "requires the live CPU Ollama qualification workflow")
class LiveRemoteWorkerTest(unittest.TestCase):
    def test_real_ollama_worker_streams_through_controller(self):
        ollama=os.environ.get("OLLAMA_HOST","http://127.0.0.1:11434").rstrip("/")
        model=os.environ.get("MATRIXFLOW_LIVE_WORKER_MODEL","qwen2.5:1.5b")
        with tempfile.TemporaryDirectory() as tmp:
            db=str(Path(tmp)/"assistant.sqlite3")
            store=AssistantStore(db);pool=WorkerPool(db)
            handler=make_handler(store,None,"",time.monotonic(),public_mode=True,
              worker_pool=pool,worker_token=TOKEN)
            httpd=ThreadingHTTPServer(("127.0.0.1",0),handler)
            thread=threading.Thread(target=httpd.serve_forever,daemon=True);thread.start()
            env=os.environ.copy();env["MATRIXFLOW_WORKER_TOKEN"]=TOKEN
            env["MATRIXFLOW_CONTROLLER_URL"]="http://127.0.0.1:%d"%httpd.server_address[1]
            env["MATRIXFLOW_WORKER_ID"]="live-agent-01";env["MATRIXFLOW_WORKER_ROLE"]="live qualification"
            env["SWARM_MODEL"]=model;env["OLLAMA_HOST"]=ollama
            process=subprocess.Popen([sys.executable,"experiments/agent_assistant/worker_daemon.py",
              "--url",env["MATRIXFLOW_CONTROLLER_URL"],"--worker-id","live-agent-01",
              "--role","live qualification","--model",model,"--minutes","5"],
              env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                deadline=time.monotonic()+60
                while time.monotonic()<deadline:
                    if any(x["worker_id"]=="live-agent-01" and x["status"]=="online" for x in pool.list_workers()):
                        break
                    if process.poll() is not None: self.fail("worker daemon exited before registration")
                    time.sleep(0.5)
                else:self.fail("worker did not register within 60 seconds")
                started=time.monotonic()
                job=pool.create_job("Reply with exactly "+EXPECTED+" and nothing else.","live-agent-01")
                deadline=time.monotonic()+300
                snapshot=None
                while time.monotonic()<deadline:
                    snapshot=pool.get_job(job["job_id"])
                    if snapshot["status"] in ("complete","failed"):break
                    if process.poll() is not None:self.fail("worker daemon exited during inference")
                    time.sleep(0.5)
                self.assertIsNotNone(snapshot)
                self.assertEqual(snapshot["status"],"complete",snapshot.get("error"))
                self.assertIn(EXPECTED,snapshot["response"])
                print("MATRIXFLOW_REMOTE_WORKER_LIVE_PASS",{
                  "model":model,"worker_id":"live-agent-01",
                  "response_chars":len(snapshot["response"]),
                  "elapsed_seconds":round(time.monotonic()-started,2),
                  "metrics":snapshot.get("metrics")
                })
            finally:
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill()
                httpd.shutdown();httpd.server_close();thread.join(timeout=2)

if __name__=="__main__":unittest.main(verbosity=2)
