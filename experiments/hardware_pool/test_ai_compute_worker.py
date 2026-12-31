import json, os, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from worker import WorkerRuntime, validate_task


MODEL="qwen3:0.6b"


class FakeOllamaHandler(BaseHTTPRequestHandler):
    calls=[]

    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path != "/api/tags":
            self.send_error(404)
            return
        body=json.dumps({"models":[{"name":MODEL,"model":MODEL,"digest":"sha256:matrixflow-test-digest"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/chat":
            self.send_error(404)
            return
        size=int(self.headers.get("Content-Length","0"))
        request=json.loads(self.rfile.read(size))
        self.__class__.calls.append(request)
        body=json.dumps({
            "model":MODEL,
            "message":{"role":"assistant","content":"MATRIXFLOW_AI_READY"},
            "prompt_eval_count":12,
            "eval_count":3,
            "eval_duration":1000000000,
            "total_duration":1500000000,
            "done":True,
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class AIComputeWorkerTests(unittest.TestCase):
    def setUp(self):
        self.previous={key:os.environ.get(key) for key in (
            "MATRIXFLOW_OLLAMA_URL","MATRIXFLOW_OLLAMA_MODEL")}
        FakeOllamaHandler.calls=[]
        self.server=ThreadingHTTPServer(("127.0.0.1",0),FakeOllamaHandler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        os.environ["MATRIXFLOW_OLLAMA_URL"]=f"http://127.0.0.1:{self.server.server_port}"
        os.environ["MATRIXFLOW_OLLAMA_MODEL"]=MODEL

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        for key,value in self.previous.items():
            if value is None:
                os.environ.pop(key,None)
            else:
                os.environ[key]=value

    def test_worker_discovers_local_model_capability(self):
        worker=WorkerRuntime("ai-worker-test")
        self.assertIn("ai.chat",worker.capabilities)
        self.assertTrue(worker.inventory["ai_inference"]["available"])
        self.assertEqual(worker.inventory["ai_inference"]["model"],MODEL)
        self.assertEqual(worker.inventory["ai_inference"]["model_digest"],"sha256:matrixflow-test-digest")

    def test_ai_chat_executes_through_local_ollama_api(self):
        worker=WorkerRuntime("ai-worker-test")
        result=worker.execute({
            "task_id":"ai-chat-test",
            "capability":"ai.chat",
            "payload":{"prompt":"Return the MatrixFlow readiness token.","max_tokens":24},
        })
        self.assertEqual(result["status"],"success",result)
        output=result["output"]
        self.assertEqual(output["response"],"MATRIXFLOW_AI_READY")
        self.assertEqual(output["generated_tokens"],3)
        self.assertEqual(output["tokens_per_second"],3.0)
        self.assertTrue(output["response_sha256"])
        sent=FakeOllamaHandler.calls[-1]
        self.assertEqual(sent["model"],MODEL)
        self.assertFalse(sent["stream"])
        self.assertFalse(sent["think"])
        self.assertEqual(sent["options"]["temperature"],0)
        self.assertEqual(sent["options"]["num_predict"],24)

    def test_ai_chat_rejects_extra_payload_fields_and_oversized_generation(self):
        with self.assertRaises(ValueError):
            validate_task({"task_id":"bad","capability":"ai.chat",
                           "payload":{"prompt":"hello","tools":["shell"]}})
        with self.assertRaises(ValueError):
            validate_task({"task_id":"bad","capability":"ai.chat",
                           "payload":{"prompt":"hello","max_tokens":100000}})

    def test_non_loopback_ollama_endpoint_never_advertises_ai_chat(self):
        os.environ["MATRIXFLOW_OLLAMA_URL"]="http://192.0.2.1:11434"
        worker=WorkerRuntime("no-remote-ai")
        self.assertNotIn("ai.chat",worker.capabilities)
        self.assertFalse(worker.inventory["ai_inference"]["available"])

    def test_compiled_bitsliced_fp4_kernel_matches_python_reference(self):
        library=os.environ.get("MATRIXFLOW_FP4_LIBRARY")
        if not library:
            self.skipTest("compiled FP4 kernel not configured in this test environment")
        worker=WorkerRuntime("bitsliced-fp4-test")
        self.assertIsNotNone(worker.fp4_kernel)
        self.assertEqual(worker.inventory["fp4_logic"]["engine"],"c-lut2-bitsliced64")
        left=[(i*7+15)&15 for i in range(257)]
        right=[(i*11+3)&15 for i in range(257)]
        result=worker.execute({"task_id":"fp4-257","capability":"fp4.vector_add",
                               "payload":{"a":left,"b":right}})
        self.assertEqual(result["status"],"success",result)
        self.assertEqual(result["output"]["engine"],"c-lut2-bitsliced64")
        self.assertEqual(result["output"]["values"],[(a+b)&15 for a,b in zip(left,right)])
        self.assertEqual(result["output"]["cells"],257)

    def test_fp4_and_inspection_capabilities_remain_available_without_ai(self):
        os.environ.pop("MATRIXFLOW_OLLAMA_MODEL",None)
        worker=WorkerRuntime("fp4-only")
        self.assertIn("fp4.vector_add",worker.capabilities)
        self.assertIn("system.inspect",worker.capabilities)
        result=worker.execute({"task_id":"fp4","capability":"fp4.vector_add",
                               "payload":{"a":[15,2],"b":[1,3]}})
        self.assertEqual(result["status"],"success")
        self.assertEqual(result["output"]["values"],[0,5])


if __name__=="__main__":
    unittest.main()
