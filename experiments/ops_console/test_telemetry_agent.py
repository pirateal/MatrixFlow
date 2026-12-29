import importlib.util
from pathlib import Path
import unittest
import json
import tempfile
import threading
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

SPEC = importlib.util.spec_from_file_location("telemetry_agent", Path(__file__).with_name("telemetry_agent.py"))
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

class TelemetrySanitizationTests(unittest.TestCase):
    def test_whitelists_worker_fields_and_clamps_metrics(self):
        result = MODULE.sanitize({
            "workers": [{"id":"node-a", "arch":"aarch64", "state":"ACTIVE",
                         "cpu":150, "mem":-4, "secret":"do-not-export",
                         "private_ip":"10.0.0.1"}],
            "links_count": 9000, "services_count": 2,
            "handover_state":"PROMOTING", "environment":{"TOKEN":"secret"}
        })
        self.assertEqual(result["workers"][0]["cpu"], 100)
        self.assertEqual(result["workers"][0]["mem"], 0)
        self.assertNotIn("secret", result["workers"][0])
        self.assertNotIn("private_ip", result["workers"][0])
        self.assertNotIn("environment", result)
        self.assertEqual(result["links_count"], 4096)

    def test_rejects_non_object_snapshot(self):
        with self.assertRaises(ValueError):
            MODULE.sanitize([])

    def test_unknown_worker_state_becomes_offline(self):
        result = MODULE.sanitize({"workers":[{"state":"ROOT_ACCESS"}]})
        self.assertEqual(result["workers"][0]["state"], "OFFLINE")

    def test_model_and_audio_capabilities_are_allowlisted(self):
        result = MODULE.sanitize({
            "models": [{
                "id": "qwen-runner", "worker_id": "arm-01",
                "provider": "openai-compatible", "model": "Qwen3",
                "protocol": "chat-completions", "quantization": "Q4_K_M",
                "modalities": ["text", "audio", "secret"],
                "tool_calling": True, "context_tokens": 32768,
                "state": "ONLINE", "endpoint": "http://10.0.0.1:8080",
                "api_key": "never-export"
            }],
            "audio_services": [
                {"id":"stt-a","worker_id":"x86-01","kind":"stt","model":"whisper",
                 "languages":["en","fr"],"sample_rate_hz":16000,"state":"ONLINE",
                 "private_path":"/secret"},
                {"id":"bad","kind":"shell","model":"unsafe"}
            ]
        })
        self.assertEqual(len(result["models"]), 1)
        model = result["models"][0]
        self.assertEqual(model["modalities"], ["text", "audio"])
        self.assertTrue(model["tool_calling"])
        self.assertEqual(model["context_tokens"], 32768)
        self.assertNotIn("endpoint", model)
        self.assertNotIn("api_key", model)
        self.assertEqual(len(result["audio_services"]), 1)
        self.assertEqual(result["audio_services"][0]["kind"], "stt")
        self.assertNotIn("private_path", result["audio_services"][0])

    def test_invalid_model_state_and_unbounded_values_are_clamped(self):
        result = MODULE.sanitize({
            "models":[{"state":"ROOT","context_tokens":999999999}],
            "audio_services":[{"kind":"tts","state":"ROOT","sample_rate_hz":9999999}]
        })
        self.assertEqual(result["models"][0]["state"], "OFFLINE")
        self.assertEqual(result["models"][0]["context_tokens"], 10000000)
        self.assertEqual(result["audio_services"][0]["state"], "OFFLINE")
        self.assertEqual(result["audio_services"][0]["sample_rate_hz"], 384000)

    def test_capabilities_http_endpoint_returns_only_service_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            snapshot = Path(temp) / "status.json"
            snapshot.write_text(json.dumps({
                "workers": [],
                "models": [{"id":"local-llm","worker_id":"cpu-a","model":"Qwen3",
                            "tool_calling":True,"state":"ONLINE",
                            "api_key":"do-not-return","endpoint":"http://127.0.0.1:8080"}],
                "audio_services": [{"id":"tts-1","kind":"tts","model":"Piper",
                                    "worker_id":"cpu-b","state":"ONLINE"}]
            }), encoding="utf-8")
            old_snapshot = MODULE.Handler.snapshot
            MODULE.Handler.snapshot = snapshot
            server = ThreadingHTTPServer(("127.0.0.1", 0), MODULE.Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urlopen(f"http://127.0.0.1:{server.server_port}/api/v1/capabilities") as response:
                    payload = json.loads(response.read())
                self.assertEqual(payload["models"][0]["id"], "local-llm")
                self.assertEqual(payload["audio_services"][0]["kind"], "tts")
                self.assertNotIn("api_key", payload["models"][0])
                self.assertNotIn("endpoint", payload["models"][0])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)
                MODULE.Handler.snapshot = old_snapshot

if __name__ == "__main__":
    unittest.main()
