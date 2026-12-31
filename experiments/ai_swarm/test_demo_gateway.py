"""End-to-end HTTP contract tests for the temporary Ollama demo gateway."""
import json
import sys
import threading
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_gateway


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        data = {"models":[{"name":"qwen2.5:1.5b"},{"name":"tinyllama:1.1b"}]}
        raw = json.dumps(data).encode()
        self.send_response(200); self.send_header("Content-Length",str(len(raw)))
        self.end_headers(); self.wfile.write(raw)
    def do_POST(self):
        n=int(self.headers.get("Content-Length","0")); body=json.loads(self.rfile.read(n))
        data={"message":{"content":"MatrixFlow demo response: "+body["messages"][-1]["content"]},
              "eval_count":17,"total_duration":123456}
        raw=json.dumps(data).encode()
        self.send_response(200); self.send_header("Content-Length",str(len(raw)))
        self.end_headers(); self.wfile.write(raw)


class GatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ollama=ThreadingHTTPServer(("127.0.0.1",0),FakeOllama)
        cls.ot=threading.Thread(target=cls.ollama.serve_forever,daemon=True); cls.ot.start()
        cls.gateway=ThreadingHTTPServer(("127.0.0.1",0),demo_gateway.Handler)
        cls.gateway.static_dir=Path(__file__).resolve().parents[2]/"docs"/"swarm"
        cls.gateway.ollama_url="http://127.0.0.1:%d"%cls.ollama.server_port
        cls.gateway.model="qwen2.5:1.5b"; cls.gateway.second_model="tinyllama:1.1b"; cls.gateway.started=0
        cls.tempdir=tempfile.TemporaryDirectory()
        cls.gateway.fabric=demo_gateway.IntelligenceFabric(Path(cls.tempdir.name)/"fabric.db")
        cls.gateway.worker_id="demo-preview-worker"
        cls.gateway.inference_lock=threading.BoundedSemaphore(1)
        cls.gateway.generation_profile="fast"
        cls.gateway.fabric.register_worker(cls.gateway.worker_id,
            {"architecture":"x86_64","logical_cpus":4,"memory_mb":8192},
            [{"service_id":"fake-qwen","service_type":"llm",
              "capabilities":["llm.chat","agent.run"],"cpu_cores":0.5,"memory_mb":1024,"status":"ready"}])
        from collections import defaultdict,deque
        cls.gateway.requests=defaultdict(deque)
        cls.gt=threading.Thread(target=cls.gateway.serve_forever,daemon=True); cls.gt.start()
        cls.base="http://127.0.0.1:%d"%cls.gateway.server_port
    @classmethod
    def tearDownClass(cls):
        cls.gateway.shutdown(); cls.gateway.server_close()
        cls.ollama.shutdown(); cls.ollama.server_close()
        cls.tempdir.cleanup()
    def get_json(self,path):
        with urlopen(self.base+path,timeout=3) as r: return json.load(r)
    def post_json(self,path,payload):
        req=Request(self.base+path,data=json.dumps(payload).encode(),
                    headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=3) as r: return json.load(r)
    def test_health_reports_model_ready(self):
        data=self.get_json("/api/health")
        self.assertEqual(data["status"],"ready")
        self.assertIn("qwen2.5:1.5b",data["model"])
    def test_two_model_roundtrip_returns_both_agents(self):
        data=self.post_json("/api/duo/run",{"message":"Say hello"})
        self.assertEqual(data["mode"],"two-model-roundtrip")
        self.assertIn("Say hello",data["agent_a"]["response"])
        self.assertIn("Agent A said",data["agent_b"]["response"])
        self.assertEqual(data["agent_a"]["model"],"qwen2.5:1.5b")
        self.assertEqual(data["agent_b"]["model"],"tinyllama:1.1b")
    def test_agent_catalogue_has_specialist_roles(self):
        data=self.get_json("/api/agents")
        self.assertTrue({"architect","engineer","researcher","tester","coordinator","integrator","verifier","performance","operator","documenter"} <=
                        {x["id"] for x in data["agents"]})
    def test_chat_returns_real_backend_completion(self):
        data=self.post_json("/api/chat",{"agent":"architect","message":"Say hello"})
        self.assertTrue(data["ok"]); self.assertIn("Say hello",data["response"])
        self.assertEqual(data["model"],"qwen2.5:1.5b")
        self.assertEqual(data["task_status"],"completed")
        self.assertEqual(data["worker_id"],"demo-preview-worker")
        self.assertEqual(self.get_json("/api/fabric/status")["task_counts"]["completed"],1)
    def test_engineer_role_routes_through_agent_endpoint(self):
        data=self.post_json("/api/agent/run",{"agent":"engineer","message":"Design a test"})
        self.assertEqual(data["agent"],"engineer")
        self.assertIn("Design a test",data["response"])
    def test_fabric_status_reports_registered_demo_worker(self):
        data=self.get_json("/api/fabric/status")
        self.assertEqual(data["workers"][0]["worker_id"],"demo-preview-worker")
        self.assertIn("agent.run",data["services"][0]["capabilities"])
    def test_unknown_agent_is_rejected(self):
        with self.assertRaises(HTTPError) as ctx:
            self.post_json("/api/agent/run",{"agent":"shell","message":"run command"})
        self.assertEqual(ctx.exception.code,400)
    def test_safe_tool_catalogue_is_available(self):
        data=self.get_json("/api/tools")
        names={x["name"] for x in data["tools"]}
        self.assertTrue({"system_status","list_models","fabric_status","run_self_test","set_runtime_profile"} <= names)
        self.assertIn("No shell",data["policy"])
    def test_system_status_reports_runner(self):
        data=self.get_json("/api/system/status")
        self.assertEqual(data["worker_id"],"demo-preview-worker")
        self.assertGreaterEqual(data["logical_cpus"],1)
        self.assertIn("runtime_profile",data)
    def test_agent_self_test(self):
        data=self.post_json("/api/tools/run",{"tool":"run_self_test","arguments":{}})
        self.assertTrue(data["result"]["fabric_worker_registered"])
        self.assertTrue(data["result"]["dashboard_files_present"])
        self.assertEqual(data["result"]["model_runtime"],"ready")
    def test_agent_can_change_only_bounded_runtime_profile(self):
        data=self.post_json("/api/tools/run",{"tool":"set_runtime_profile","arguments":{"profile":"balanced"}})
        self.assertTrue(data["result"]["changed"])
        self.assertEqual(self.gateway.generation_profile,"balanced")
        with self.assertRaises(HTTPError) as ctx:
            self.post_json("/api/tools/run",{"tool":"set_runtime_profile","arguments":{"profile":"unrestricted"}})
        self.assertEqual(ctx.exception.code,400)
    def test_arbitrary_tool_name_is_rejected(self):
        with self.assertRaises(HTTPError) as ctx:
            self.post_json("/api/tools/run",{"tool":"run_shell","arguments":{"command":"id"}})
        self.assertEqual(ctx.exception.code,400)


if __name__=="__main__": unittest.main(verbosity=2)
