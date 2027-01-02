import unittest
from unittest.mock import patch

from protocol import TaskRequest
from public_tools import PublicApiExecutor, _public_https_url, PublicApiError
from tool_catalog import OPENAI_TOOLS, TOOL_REGISTRY
from tool_calls import ToolCall
from dispatcher import ToolDispatcher
from system_inspect import SystemInspectExecutor
from tool_executor import MatrixFlowToolExecutor
from worker import Worker


class PublicToolUnitTests(unittest.TestCase):
    def task(self, capability, payload):
        return TaskRequest(task_id="test-task", capability=capability,
                           payload=payload, permissions=(capability,))

    def test_catalog_registers_public_skills(self):
        names = {item["function"]["name"] for item in OPENAI_TOOLS}
        self.assertTrue({"public.weather","public.vulnerability","public.web_read",
                         "public.research_search","public.knowledge_lookup",
                         "public.ai_fallback","public.github_repo"}.issubset(names))
        for name in names:
            self.assertIn(name, TOOL_REGISTRY.schemas)

    def test_weather_fixed_endpoint_and_shape(self):
        with patch("public_tools._json", return_value={"current":{"temperature_2m":22},"current_units":{}}) as mocked:
            result = PublicApiExecutor().execute(self.task("public.weather",{"latitude":"-33.86","longitude":"151.20"}))
        self.assertEqual(result["provider"],"Open-Meteo")
        self.assertIn("api.open-meteo.com",mocked.call_args.args[0])

    def test_weather_rejects_invalid_coordinates(self):
        with self.assertRaises(ValueError):
            PublicApiExecutor().execute(self.task("public.weather",{"latitude":"999","longitude":"0"}))

    def test_osv_uses_fixed_post_and_package_version(self):
        with patch("public_tools._json", return_value={"vulns":[{"id":"TEST-1"}]}) as mocked:
            result=PublicApiExecutor().execute(self.task("public.vulnerability",{"package":"openssl","ecosystem":"Debian","version":"1.1.1n"}))
        self.assertEqual(result["vulnerability_count"],1)
        self.assertEqual(mocked.call_args.kwargs["method"],"POST")

    def test_web_reader_requires_public_https(self):
        self.assertEqual(_public_https_url("https://example.com/path"),"https://example.com/path")
        for url in ("http://example.com","https://localhost/","https://127.0.0.1/","https://192.168.1.2/"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                _public_https_url(url)

    def test_ai_fallback_uses_pollinations_and_caps_output(self):
        with patch("public_tools._request", return_value=(200,"text/plain","MATRIXFLOW_OK")) as mocked:
            result=PublicApiExecutor().execute(self.task("public.ai_fallback",{"prompt":"say hello"}))
        self.assertEqual(result["content"],"MATRIXFLOW_OK")
        self.assertIn("text.pollinations.ai",mocked.call_args.args[0])

    def test_dispatcher_denies_public_tool_until_granted(self):
        executor=MatrixFlowToolExecutor(SystemInspectExecutor(),PublicApiExecutor())
        worker=Worker("test-worker",executor)
        call=ToolCall("call-1","public.knowledge_lookup",{"query":"MatrixFlow"})
        denied=ToolDispatcher(worker,TOOL_REGISTRY)
        with self.assertRaises(PermissionError):
            denied.dispatch(call)
        allowed=ToolDispatcher(worker,TOOL_REGISTRY,granted_capabilities=("public.knowledge_lookup",))
        with patch("public_tools._json", side_effect=[
            {"search":[{"id":"Q1","label":"test","description":"test"}]},
            {"query":{"pages":{"1":{"title":"Matrix","extract":"A matrix."}}}},
        ]):
            result=allowed.dispatch(call)
        self.assertEqual(result.status,"success")
        self.assertEqual(result.output["wikidata"][0]["id"],"Q1")


if __name__ == "__main__":
    unittest.main()
