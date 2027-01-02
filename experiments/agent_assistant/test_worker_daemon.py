#!/usr/bin/env python3
import json, tempfile, threading, time, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from server import AssistantStore, make_handler
from worker_pool import WorkerPool
from worker_daemon import RelayClient

TOKEN="worker-daemon-test-"+"z"*40

class FakeOllama(BaseHTTPRequestHandler):
    last_messages=[]
    def do_GET(self):
        self.send_response(200);self.send_header("Content-Type","application/json");self.end_headers()
        self.wfile.write(b'{"models":[]}')
    def do_POST(self):
        raw_body=self.rfile.read(int(self.headers.get("Content-Length","0")))
        FakeOllama.last_messages=json.loads(raw_body.decode("utf-8")).get("messages",[])
        events=[
          {"message":{"content":"Hello "},"done":False},
          {"message":{"content":"from worker"},"done":False},
          {"message":{"content":""},"done":True,"eval_count":3,"eval_duration":100000000},
        ]
        raw="".join(json.dumps(e)+"\n" for e in events).encode()
        self.send_response(200);self.send_header("Content-Type","application/x-ndjson")
        self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
    def log_message(self,*args):pass

class WorkerDaemonIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        db=str(Path(self.tmp.name)/"assistant.sqlite3")
        self.store=AssistantStore(db);self.pool=WorkerPool(db)
        handler=make_handler(self.store,None,"",time.monotonic(),public_mode=True,
          worker_pool=self.pool,worker_token=TOKEN)
        self.controller=ThreadingHTTPServer(("127.0.0.1",0),handler)
        self.controller_thread=threading.Thread(target=self.controller.serve_forever,daemon=True)
        self.controller_thread.start()
        self.ollama=ThreadingHTTPServer(("127.0.0.1",0),FakeOllama)
        self.ollama_thread=threading.Thread(target=self.ollama.serve_forever,daemon=True)
        self.ollama_thread.start()
    def tearDown(self):
        for server in (self.controller,self.ollama):server.shutdown();server.server_close()
        self.controller_thread.join(timeout=2);self.ollama_thread.join(timeout=2);self.tmp.cleanup()
    def test_streamed_worker_response_reaches_dashboard(self):
        self.pool.register("agent-01","architect","test-model")
        job=self.pool.create_job("say hello","agent-01")
        self.pool.claim("agent-01")
        client=RelayClient("http://127.0.0.1:%d"%self.controller.server_address[1],TOKEN)
        history=[{"role":"user","content":"Earlier context"},{"role":"assistant","content":"Acknowledged"}]
        client.stream_model("test-model","say hello",client,"agent-01",job["job_id"],
          "http://127.0.0.1:%d"%self.ollama.server_address[1],10,history)
        snapshot=self.pool.get_job(job["job_id"])
        self.assertEqual(snapshot["status"],"complete")
        self.assertEqual(snapshot["response"],"Hello from worker")
        self.assertEqual(snapshot["metrics"]["tokens_per_second"],30.0)
        self.assertIsNotNone(snapshot["metrics"]["time_to_first_token_ms"])
        self.assertEqual(FakeOllama.last_messages[1:],history+[{"role":"user","content":"say hello"}])
    def test_remote_controller_requires_https(self):
        with self.assertRaisesRegex(ValueError,"requires HTTPS"):
            RelayClient("http://example.com",TOKEN)
    def test_worker_token_minimum_length(self):
        with self.assertRaisesRegex(ValueError,"at least 32"):
            RelayClient("https://example.com","short")

if __name__=="__main__":unittest.main()
