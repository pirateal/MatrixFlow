import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from server import (
    AgentService, AssistantStore, OllamaClient, make_handler, validate_plan,
)


def good_plan():
    return {
        "summary": "Build a small project status feature and verify it.",
        "assumptions": ["The repository is available in the workspace."],
        "questions": ["Which target branch should receive the change?"],
        "subtasks": [{
            "title": "Inspect the project",
            "purpose": "Understand the current structure.",
            "steps": ["List the relevant files.", "Read the existing implementation."],
            "acceptance_criteria": ["The relevant modules and tests are identified."],
            "risk": "low",
        }],
        "acceptance_criteria": ["The change is tested."],
        "risks": ["The existing API may have compatibility constraints."],
        "tool_requests": [],
    }


class PlanValidationTests(unittest.TestCase):
    def test_accepts_valid_plan_and_normalizes_tool_results(self):
        result = validate_plan(good_plan())
        self.assertEqual(result["summary"], good_plan()["summary"])
        self.assertEqual(result["tool_results"], [])
        self.assertEqual(len(result["subtasks"]), 1)

    def test_rejects_unsafe_tool(self):
        plan = good_plan()
        plan["tool_requests"] = [{
            "name": "shell.run", "arguments": {"command": "id"}, "reason": "inspect runner"
        }]
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_rejects_too_many_subtasks(self):
        plan = good_plan()
        plan["subtasks"] = [good_plan()["subtasks"][0]] * 11
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_rejects_missing_acceptance_criteria(self):
        plan = good_plan()
        plan["subtasks"][0]["acceptance_criteria"] = []
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_rejects_unknown_or_non_allowlisted_tool_arguments(self):
        plan = good_plan()
        plan["tool_requests"] = [{
            "name": "public.github_repo", "arguments": {"owner": "a", "repo": "b", "write": True},
            "reason": "look up repository",
        }]
        with self.assertRaises(ValueError):
            validate_plan(plan)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "assistant.sqlite3")
        self.store = AssistantStore(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_task_queue_plan_and_approval_state_machine(self):
        task = self.store.create_task("Build an assistant dashboard.")
        self.assertEqual(task["status"], "queued")
        claimed = self.store.claim_task()
        self.assertEqual(claimed["id"], task["id"])
        self.assertEqual(self.store.get_task(task["id"])["status"], "planning")
        plan = validate_plan(good_plan())
        self.store.finish_plan(task["id"], plan)
        self.assertEqual(self.store.get_task(task["id"])["status"], "awaiting_approval")
        self.assertTrue(self.store.approve_task(task["id"]))
        self.assertEqual(self.store.get_task(task["id"])["status"], "approved")
        self.assertFalse(self.store.approve_task(task["id"]))
        self.assertEqual(self.store.counts()["approved"], 1)

    def test_conversation_messages_are_queued_and_completed(self):
        task = self.store.create_task("Plan a network test.")
        message = self.store.add_message(task["id"], "Please include an ARM64 test.")
        self.assertEqual(message["status"], "pending")
        claimed = self.store.claim_message()
        self.assertEqual(claimed["id"], message["id"])
        self.store.complete_message(message["id"], task["id"], "I will include the ARM64 test.")
        messages = self.store.messages(task["id"])
        self.assertEqual([m["role"] for m in messages], ["user", "user", "assistant"])
        self.assertEqual(messages[-1]["content"], "I will include the ARM64 test.")

    def test_event_ledger_is_append_only_and_readable(self):
        task = self.store.create_task("Explain the plan.")
        events = self.store.events(task["id"])
        self.assertGreaterEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "task.created")
        self.assertEqual(events[0]["details"]["prompt"], "Explain the plan.")

    def test_cancel_only_changes_eligible_task(self):
        task = self.store.create_task("Cancel me.")
        self.assertTrue(self.store.cancel_task(task["id"]))
        self.assertEqual(self.store.get_task(task["id"])["status"], "cancelled")
        self.assertFalse(self.store.cancel_task(task["id"]))


class AgentServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = AssistantStore(os.path.join(self.tmp.name, "assistant.sqlite3"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_task_plan_records_model_and_safe_tool_trace(self):
        task = self.store.create_task("Research matrix computation and propose a plan.", allow_public_tools=True)
        claimed = self.store.claim_task()
        model = OllamaClient("http://127.0.0.1:11434", "fake-model")
        service = AgentService(self.store, model)
        plan = good_plan()
        plan["tool_requests"] = [{
            "name": "public.research_search",
            "arguments": {"query": "matrix computation"},
            "reason": "Find relevant scientific background.",
        }]
        with patch.object(model, "plan", return_value=(validate_plan(plan), {
            "provider": "Ollama (local CPU)", "model": "fake-model", "elapsed_ms": 12,
            "response_chars": 500,
        })), patch("server.PublicApiExecutor.execute", return_value={
            "providers": ["arXiv", "OpenAlex"], "query": "matrix computation"
        }) as execute:
            service._process_task(claimed)
        result = self.store.get_task(task["id"])
        self.assertEqual(result["status"], "awaiting_approval")
        self.assertEqual(len(result["plan"]["tool_results"]), 1)
        self.assertEqual(execute.call_count, 1)
        events = self.store.events(task["id"])
        names = [e["event"] for e in events]
        self.assertIn("tool.started", names)
        self.assertIn("tool.completed", names)
        self.assertIn("model.response", names)
        messages = self.store.messages(task["id"])
        self.assertEqual(len(messages), 2)
        self.assertIn("Research matrix", messages[0]["content"])
        self.assertIn("prepared a task breakdown", messages[1]["content"])

    def test_task_without_public_tool_consent_skips_model_tool_requests(self):
        task = self.store.create_task("Research private project details.")
        claimed = self.store.claim_task()
        model = OllamaClient("http://127.0.0.1:11434", "fake-model")
        service = AgentService(self.store, model)
        plan = good_plan()
        plan["tool_requests"] = [{
            "name": "public.research_search",
            "arguments": {"query": "matrix computation"},
            "reason": "Possible background context.",
        }]
        with patch.object(model, "plan", return_value=(validate_plan(plan), {
            "provider": "Ollama (local CPU)", "model": "fake-model", "elapsed_ms": 12,
            "response_chars": 500,
        })), patch("server.PublicApiExecutor.execute") as execute:
            service._process_task(claimed)
        self.assertEqual(execute.call_count, 0)
        result = self.store.get_task(task["id"])
        self.assertEqual(result["plan"]["tool_results"][0]["status"], "skipped_permission")
        self.assertIn("tool.skipped", [e["event"] for e in self.store.events(task["id"])])

    def test_invalid_model_plan_fails_task_honestly(self):
        task = self.store.create_task("Build a task breakdown.")
        claimed = self.store.claim_task()
        model = OllamaClient("http://127.0.0.1:11434", "fake-model")
        service = AgentService(self.store, model)
        with patch.object(model, "plan", side_effect=RuntimeError("malformed model JSON")):
            service._process_task(claimed)
        self.assertEqual(self.store.get_task(task["id"])["status"], "failed")
        self.assertIn("malformed model JSON", self.store.get_task(task["id"])["error"])


class HttpApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.store = AssistantStore(os.path.join(cls.tmp.name, "http.sqlite3"))
        cls.model = OllamaClient("http://127.0.0.1:1", "test-model")
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(
            cls.store, cls.model, "test-dashboard-token", 1.0
        ))
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = "http://127.0.0.1:%d" % cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def test_health_is_public_but_task_data_requires_token(self):
        with urlopen(self.base + "/api/v1/health", timeout=3) as response:
            self.assertEqual(response.status, 200)
        with self.assertRaises(HTTPError) as ctx:
            urlopen(self.base + "/api/v1/tasks", timeout=3)
        self.assertEqual(ctx.exception.code, 401)

    def test_authenticated_task_creation(self):
        body = json.dumps({"prompt": "Plan a CPU-only benchmark."}).encode()
        req = Request(self.base + "/api/v1/tasks", data=body, method="POST", headers={
            "Authorization": "Bearer test-dashboard-token",
            "Content-Type": "application/json",
            "Origin": self.base,
        })
        with urlopen(req, timeout=3) as response:
            self.assertEqual(response.status, 201)
            data = json.loads(response.read())
        self.assertEqual(data["task"]["status"], "queued")
        self.assertEqual(data["task"]["prompt"], "Plan a CPU-only benchmark.")

    def test_public_mode_allows_anonymous_status_and_task_creation(self):
        public_server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(
            self.store, self.model, "", 1.0, public_mode=True
        ))
        public_thread = threading.Thread(target=public_server.serve_forever, daemon=True)
        public_thread.start()
        base = "http://127.0.0.1:%d" % public_server.server_address[1]
        try:
            with urlopen(base + "/api/v1/health", timeout=3) as response:
                health = json.loads(response.read())
            self.assertTrue(health["public_access"])
            self.assertFalse(health["authenticated_controls"])

            with urlopen(base + "/api/v1/status", timeout=3) as response:
                self.assertEqual(response.status, 200)

            body = json.dumps({"prompt": "Build an open demonstration task."}).encode()
            req = Request(base + "/api/v1/tasks", data=body, method="POST", headers={
                "Content-Type": "application/json",
                "Origin": base,
            })
            with urlopen(req, timeout=3) as response:
                self.assertEqual(response.status, 201)
                data = json.loads(response.read())
            self.assertEqual(data["task"]["prompt"], "Build an open demonstration task.")
        finally:
            public_server.shutdown()
            public_server.server_close()

    def test_cross_origin_task_creation_is_rejected(self):
        body = json.dumps({"prompt": "Should not enter."}).encode()
        req = Request(self.base + "/api/v1/tasks", data=body, method="POST", headers={
            "Authorization": "Bearer test-dashboard-token",
            "Content-Type": "application/json",
            "Origin": "https://attacker.invalid",
        })
        with self.assertRaises(HTTPError) as ctx:
            urlopen(req, timeout=3)
        self.assertEqual(ctx.exception.code, 403)


if __name__ == "__main__":
    unittest.main()
